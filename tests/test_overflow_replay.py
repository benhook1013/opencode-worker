"""Pinned native overflow replay copies part metadata, unlike manual follow-ups."""
import unittest
from unittest.mock import call, patch

import native_transport as transport


def user(identifier, parts):
    return {'info': {'id': identifier, 'role': 'user'}, 'parts': parts}


def assistant(identifier, parent, summary=False):
    return {'info': {'id': identifier, 'role': 'assistant', 'parentID': parent,
                     'summary': summary, 'finish': 'stop', 'time': {'completed': 1}},
            'parts': [{'type': 'text', 'text': 'Recovered answer'}]}


class OverflowReplayTests(unittest.TestCase):
    def messages(self, marker='a', overflow=True):
        return [user('a', [{'type': 'text', 'text': 'Original task',
                           'metadata': {transport.REQUEST_MARKER: 'a'}}]),
                user('b', [{'type': 'compaction', 'auto': True, 'overflow': overflow}]),
                assistant('c', 'b', summary=True),
                user('d', [{'type': 'text', 'text': 'Original task',
                           'metadata': {transport.REQUEST_MARKER: marker}}]),
                assistant('e', 'd')]

    def test_owned_overflow_replay_is_included_without_synthetic_markers(self):
        self.assertEqual([m['info']['id'] for m in transport.request_assistants(self.messages(), 'a')], ['e'])

    def test_manual_same_text_and_unrelated_markers_remain_distinct(self):
        for marker in [None, 'other-request']:
            with self.subTest(marker=marker):
                self.assertEqual(transport.request_assistants(self.messages(marker), 'a'), [])

    def test_matching_marker_requires_completed_owned_overflow(self):
        self.assertEqual(transport.request_assistants(self.messages(overflow=False), 'a'), [])
        messages = self.messages()
        messages[2]['info']['finish'] = 'error'
        self.assertEqual(transport.request_assistants(messages, 'a'), [])
        messages = self.messages()
        messages[2]['info']['parentID'] = 'unrelated'
        self.assertEqual(transport.request_assistants(messages, 'a'), [])

    def test_manual_boundary_after_replay_is_not_crossed(self):
        messages = self.messages() + [user('f', [{'type': 'text', 'text': 'Original task'}]), assistant('g', 'f')]
        self.assertEqual([m['info']['id'] for m in transport.request_assistants(messages, 'a')], ['e'])

    def test_local_stage_reserves_native_compatible_ids_without_a_request(self):
        client = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')
        rollover = (1 << 36) * 1_000_000
        with patch.object(client, 'request') as request, \
                patch.object(transport.time, 'time_ns', side_effect=[rollover - 1, rollover - 1, rollover, rollover]):
            before, before_payload = client.stage('session', 'Task', 'openai/model', 'high')
            after, after_payload = client.stage('session', 'Task', 'openai/model', 'high')
        request.assert_not_called()
        for message, payload, timestamp in ((before, before_payload, 'fffffffff000'), (after, after_payload, '000000000000')):
            self.assertRegex(message, f'^msg_{timestamp}[0-9A-Za-z]{{14}}$')
            part = payload['parts'][0]
            self.assertRegex(part['id'], f'^prt_{timestamp}[0-9A-Za-z]{{14}}$')
            self.assertEqual(part['metadata'][transport.REQUEST_MARKER], message)

    def test_delayed_reservation_does_not_adopt_prior_native_compaction(self):
        messages = self.messages(overflow=False)
        messages[3]['parts'] = [{'type': 'text', 'synthetic': True,
                                 'metadata': {'compaction_continue': True}}]
        messages.append(user('ab', [{'type': 'text', 'text': 'Distinct follow-up'}]))
        for created, message in enumerate(messages, start=1):
            message['info'].setdefault('time', {})['created'] = created

        self.assertEqual([m['info']['id'] for m in transport.request_assistants(messages[::-1], 'a')], ['e'])
        client = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')
        expected_history = [call('session', 'ab')] * 2
        expected_requests = [call('GET', '/question'), call('GET', '/session/status')] * 2

        def assert_native_reads(history, request):
            self.assertEqual(history.call_args_list, expected_history)
            self.assertEqual(request.call_args_list, expected_requests)
            history.reset_mock()
            request.reset_mock()

        def native_request(method, path):
            return {('GET', '/question'): [], ('GET', '/session/status'): {}}[(method, path)]

        with patch.object(client, 'messages_since', side_effect=lambda _session, _boundary: messages[::-1]) as history, \
                patch.object(client, 'request', side_effect=native_request) as request:
            result = client.snapshot('session', 'ab')
            assert_native_reads(history, request)
            self.assertTrue(result['current_user_request_observed'])
            self.assertFalse(result['execution_observed'])
            self.assertEqual(result['status'], 'queued')

            for identifier, created, text in (('z', 7, 'Earlier answer'), ('0', 8, 'Newest answer')):
                message = assistant(identifier, 'ab')
                message['info']['time']['created'] = created
                message['parts'][0]['text'] = text
                messages.append(message)
            result = client.snapshot('session', 'ab')
            assert_native_reads(history, request)
            self.assertEqual((result['status'], result['text']), ('complete', 'Newest answer'))

    def test_idle_snapshot_returns_recovered_answer_and_clock_epoch(self):
        client = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')
        with patch.object(client, 'messages_since', return_value=self.messages()), \
                patch.object(client, 'request', side_effect=[[], {}, [], {}]), \
                patch.object(transport, 'boot_id', return_value='fixture-boot'):
            snapshot = client.snapshot('session', 'a')
        self.assertEqual(snapshot['status'], 'complete')
        self.assertEqual(snapshot['text'], 'Recovered answer')
        self.assertEqual(snapshot['observed_boot_id'], 'fixture-boot')

    def test_length_limited_summary_allows_owned_continuation_snapshot(self):
        for overflow in (False, True):
            with self.subTest(overflow=overflow):
                messages = self.messages(overflow=overflow)
                messages[2]['info']['finish'] = 'length'
                if not overflow:
                    messages[3]['parts'] = [{'type': 'text', 'synthetic': True,
                                             'metadata': {'compaction_continue': True}}]
                client = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')
                with patch.object(client, 'messages_since', return_value=messages), \
                        patch.object(client, 'request', side_effect=[[], {}, [], {}]):
                    snapshot = client.snapshot('session', 'a')
                self.assertEqual(snapshot['status'], 'complete')
                self.assertEqual(snapshot['text'], 'Recovered answer')

    def test_length_limited_summary_retains_completion_and_ancestry_guards(self):
        for invalid in ('error', 'incomplete', 'unrelated'):
            with self.subTest(invalid=invalid):
                messages = self.messages()
                summary = messages[2]['info']
                summary['finish'] = 'length'
                if invalid == 'error':
                    summary['error'] = {'name': 'APIError', 'data': {'message': 'failure'}}
                elif invalid == 'incomplete':
                    summary['time'].pop('completed')
                else:
                    summary['parentID'] = 'unrelated'
                candidates = transport.request_assistants(messages, 'a')
                self.assertNotIn('e', [m['info']['id'] for m in candidates])
                if invalid == 'error':
                    self.assertEqual([m['info']['id'] for m in candidates], ['c'])

    def test_snapshot_clock_follows_final_native_read(self):
        client = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/fixture')
        reads = []
        def request(method, path):
            reads.append(path)
            return [] if path == '/question' else {}
        def stamp():
            self.assertEqual(reads, ['/question', '/session/status', '/question', '/session/status'])
            return 42
        with patch.object(client, 'messages_since', return_value=self.messages()), \
                patch.object(client, 'request', side_effect=request), \
                patch.object(transport.time, 'monotonic_ns', side_effect=stamp):
            snapshot = client.snapshot('session', 'a')
        self.assertEqual(snapshot['observed_at_ns'], 42)

    def test_unavailable_boot_identity_is_unknown(self):
        with patch.object(transport.Path, 'read_text', side_effect=OSError):
            self.assertIsNone(transport.boot_id())
