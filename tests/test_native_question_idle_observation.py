"""Question observations and the native idle grace use synthetic transport evidence."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import live_worker as live
import native_transport as native


class NativeQuestionIdleObservationTests(unittest.TestCase):
    def client(self):
        return native.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')

    def test_malformed_questions_are_never_empty_idle_evidence(self):
        for body in ({}, None, [{'sessionID': 's'}], [{'id': 'q', 'sessionID': ''}]):
            with self.subTest(body=body):
                api = self.client()
                with patch.object(api, '_message_absent', return_value=True), \
                        patch.object(api, 'request', return_value=body):
                    with self.assertRaisesRegex(ConnectionError, 'Malformed native question'):
                        api._cancellation_unsent_snapshot('s', 'm')
        api = self.client()
        for body in ([], [{'sessionID': 'other', 'id': 'q'}]):
            with patch.object(api, 'request', return_value=body):
                self.assertEqual(api.questions('s'), [])
        pending = {'sessionID': 's', 'id': 'q'}
        with patch.object(api, 'request', return_value=[pending]):
            self.assertEqual(api.questions('s'), [pending])

    def test_bounded_idle_snapshot_keeps_authoritative_history_and_checks_questions_last(self):
        api = self.client()
        pending = {'sessionID': 's', 'id': 'q'}
        history = [
            {'info': {'id': 'm', 'role': 'user', 'time': {'created': 1}}, 'parts': []},
            {'info': {'id': 'a', 'role': 'assistant', 'parentID': 'm', 'time': {'created': 2},
                      'error': {'name': 'MessageAbortedError', 'data': {'message': 'fixture'}}},
             'parts': []},
        ]
        for questions in ([], [pending]):
            with self.subTest(questions=questions):
                with patch.object(api, 'request', side_effect=[[], {}, {}, questions]) as request, \
                        patch.object(api, 'messages_since', return_value=history) as messages:
                    result = api.snapshot('s', 'm', bounded_cancellation=True)
                self.assertEqual(request.call_args_list, [
                    call('GET', '/question'), call('GET', '/session/status'),
                    call('GET', '/session/status'), call('GET', '/question'),
                ])
                messages.assert_called_once_with('s', 'm')
                self.assertEqual(result['native_status'], 'idle')
                self.assertEqual(result['questions'], questions)
                self.assertTrue(result['execution_observed'])
                self.assertTrue(result['current_user_request_observed'])
                self.assertEqual(result['status'], 'needs_input' if questions else 'interrupted')
                if questions:
                    self.assertNotIn('error', result)
                else:
                    self.assertEqual(result['error']['name'], 'MessageAbortedError')

    def test_status_and_wait_preserve_exact_retained_interruption(self):
        api = self.client()
        result = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                  'native_status': 'idle', 'execution_observed': True,
                  'text': 'retained partial output',
                  'error': {'name': 'SyntheticError', 'data': {'message': 'retained native detail'}}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            live.atomic(directory / 'metadata.json', {
                'session_id': 's', 'current_request_id': 'm', 'server_lifecycle': 'running',
                'current_result': result})
            with patch.object(live, 'client', return_value=api), \
                    patch.object(api, 'messages_since', return_value=[]), \
                    patch.object(api, 'request', return_value={}) as request, \
                    patch.object(api, 'wait') as native_wait:
                for read in (live.status, live.wait):
                    with self.subTest(read=read.__name__):
                        observed = read(directory)
                        self.assertEqual({k: observed[k] for k in result}, result)
                self.assertEqual(request.call_count, 2)
                request.assert_called_with('GET', '/question')
                native_wait.assert_not_called()
                self.assertEqual(live.read(directory)['current_result'], result)
                live.update(directory, current_result=None)
                with self.assertRaisesRegex(ValueError, 'Native transport unavailable'):
                    live.status(directory)
                self.assertIsNone(live.read(directory)['current_result'])

    def observe(self, api, now, *, first_busy=False, first_question=False, bounded=False, snapshot=None, no_history=False):
        history = [{'info': {'id': 'm', 'role': 'user', 'time': {'created': 1}}, 'parts': []},
                   {'info': {'id': 'a', 'role': 'assistant', 'parentID': 'm', 'time': {'created': 2}}, 'parts': []}]
        status = iter([{'s': {'type': 'busy'}} if first_busy else {}, {}, {}])
        answers = iter([[{'sessionID': 's', 'id': 'q'}] if first_question else [], [], []])

        def request(method, path):
            if path == '/question':
                return next(answers)
            if path == '/session/status':
                return next(status)
            self.assertTrue(bounded)
            self.assertEqual(path, '/session/s/message?limit=1')
            return []

        with patch.object(api, 'request', side_effect=request), \
                patch.object(api, 'messages_since', return_value=[] if no_history else history), \
                patch.object(native.time, 'monotonic', return_value=now), \
                patch.object(native, 'boot_id', return_value='fixture-boot'):
            return (snapshot or api.snapshot)('s', 'm', bounded_cancellation=bounded)

    def test_transient_first_activity_restarts_grace_but_final_status_stays_idle(self):
        for bounded in (False, True):
            for activity in (({'first_busy': True}, {'first_question': True}) if bounded else ({'first_question': True},)):
                with self.subTest(bounded=bounded, activity=activity):
                    api = self.client()
                    self.observe(api, 100)
                    new = self.observe(api, 111, bounded=bounded, **activity)
                    self.assertEqual((new['status'], new['native_status'], new['questions']),
                                     ('queued', 'idle', []))
                    self.assertEqual(new['idle_unfinished_evidence']['since'], 111)
                    self.assertEqual(self.observe(api, 112, bounded=bounded)['status'], 'queued')
                    self.assertEqual(self.observe(api, 122, bounded=bounded)['incomplete_reason'],
                                     'idle_unfinished_assistant')

    def test_child_communicates_transient_activity_to_parent_restore_guard(self):
        parent = self.client()
        initial = self.observe(parent, 100)
        old = self.observe(parent, 111)
        child = self.client()
        payload = {'url': child.url, 'directory': child.directory, 'authorization': 'fixture',
                   'operation': 'snapshot', 'session_id': 's', 'message_id': 'm',
                   'dispatch': None, 'idle': [initial['idle_unfinished_evidence']['signature'], 100]}
        output = io.StringIO()
        real_snapshot = child.snapshot
        with patch.object(native, 'NativeClient', return_value=child), \
                patch.object(native.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode()))), \
                patch.object(native.sys, 'stdout', output), \
                patch.object(child, 'snapshot',
                             side_effect=lambda *args, **kwargs: self.observe(
                                 child, 112, first_question=True, bounded=True, snapshot=real_snapshot, no_history=True)):
            native._cancellation_observation_child()
        response = json.loads(output.getvalue())
        self.assertTrue(response['idle_invalidated'])
        self.assertNotIn('idle_unfinished_evidence', response['result'])
        self.assertIsNone(response['idle'])
        # A parent that did not yet restore its old receipt must not restore it
        # after a transient active observation with no usable idle interval.
        parent = self.client()
        with patch.object(parent, '_cancellation_observation', return_value=response):
            parent.cancellation_snapshot('s', 'm')
        with patch.object(native, 'boot_id', return_value='fixture-boot'), \
                patch.object(native.time, 'monotonic', return_value=113):
            parent.restore_idle_evidence('s', 'm', old)
        self.assertEqual(self.observe(parent, 113)['idle_unfinished_evidence']['since'], 113)
