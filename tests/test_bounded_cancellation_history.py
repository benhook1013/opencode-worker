"""The isolated cancellation reader fences one authoritative idle history walk."""
import io
import json
import subprocess
from unittest import TestCase
from unittest.mock import MagicMock, patch

from native_transport import NativeClient


class BoundedCancellationHistoryTests(TestCase):
    def observe(self, final_status='idle', final_questions=(), *, initial_status='idle'):
        api = NativeClient('http://127.0.0.1:11995', 'unused', '.')
        trace = []
        pending = 0
        statuses = iter((initial_status, final_status))
        question_samples = iter(([], list(final_questions)))
        request = {'info': {'id': 'request', 'role': 'user', 'time': {'created': 1}}, 'parts': []}
        interrupted = {
            'info': {'id': 'answer', 'role': 'assistant', 'parentID': 'request',
                     'time': {'created': 2}, 'error': {'name': 'MessageAbortedError'}},
            'parts': [],
        }

        def native(method, path):
            self.assertEqual(method, 'GET')
            if path == '/session/status':
                status = next(statuses)
                trace.append(status)
                return {'session': {'type': status}}
            self.fail(f'unexpected observation: {path}')

        def questions(session):
            self.assertEqual(session, 'session')
            trace.append('questions')
            return next(question_samples)

        def open_history(method, path):
            self.assertEqual(method, 'GET')
            nonlocal pending
            pending += 1
            if pending > 5:
                raise TimeoutError('modeled cancellation budget exhausted before redundant second walk')
            initial = '/session/session/message?limit=100'
            self.assertEqual(path, initial if pending == 1 else f'{initial}&before={pending - 1}')
            trace.append('history')
            # Find the owned request only on the fifth page.
            page = [interrupted] if pending == 1 else [request] if pending == 5 else []
            response = io.StringIO(json.dumps(page))
            response.headers = {'X-Next-Cursor': str(pending)} if pending < 5 else {}
            return response

        with (patch.object(api, 'request', side_effect=native),
              patch.object(api, 'questions', side_effect=questions),
              patch.object(api, 'open', side_effect=open_history)):
            result = api.snapshot('session', 'request', bounded_cancellation=True)
        expected = ['questions', initial_status, *(['history'] * 5), 'questions', final_status]
        self.assertEqual(trace, expected)
        return result

    def test_idle_fence_uses_one_full_request_suffix(self):
        result = self.observe()
        self.assertEqual(result['request_id'], 'request')
        self.assertEqual(result['native_status'], 'idle')
        self.assertEqual(result['status'], 'interrupted')
        self.assertTrue(result['execution_observed'])

    def test_fresh_question_blocks_idle_interruption_attribution(self):
        result = self.observe(final_questions=[{'id': 'pending'}])
        self.assertEqual(result['status'], 'needs_input')
        self.assertEqual(result['questions'], [{'id': 'pending'}])

    def test_fresh_busy_sample_is_not_idle_interruption_evidence(self):
        result = self.observe(final_status='busy')
        self.assertEqual(result['native_status'], 'busy')
        self.assertEqual(result['status'], 'interrupted')

    def test_busy_snapshot_uses_one_full_request_suffix_without_a_probe(self):
        result = self.observe(initial_status='busy', final_status='busy')
        self.assertEqual(result['request_id'], 'request')
        self.assertEqual(result['native_status'], 'busy')
        self.assertEqual(result['status'], 'interrupted')
        self.assertTrue(result['execution_observed'])

    def test_isolated_observation_enforces_cap_and_discards_idle_evidence_on_timeout(self):
        api = NativeClient('http://127.0.0.1:11995', 'unused', '.')
        key = ('session', 'request')
        api.idle_unfinished[key] = (0, 0)
        child = MagicMock()
        child.__enter__.return_value = child
        child.poll.return_value = None
        child.communicate.side_effect = subprocess.TimeoutExpired('fixture', 1)
        with (patch('native_transport.subprocess.Popen', return_value=child),
              patch('native_transport.time.monotonic', side_effect=[10, 10])):
            with self.assertRaisesRegex(TimeoutError, 'deadline expired'):
                api.cancellation_snapshot(*key)
        self.assertEqual(child.communicate.call_args.kwargs['timeout'], 1)
        child.kill.assert_called_once_with()
        self.assertNotIn(key, api.idle_unfinished)
