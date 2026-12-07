"""Keep first admission and exact staged retries on the same evidence policy."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live
from native_transport import REQUEST_MARKER
import worker


class StagedRetryCompatibilityTests(unittest.TestCase):
    def test_followup_retry_preserves_retained_interruption_without_requiring_outcome_equality(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as mocks:
            root = Path(temp)
            directory = root / ('a' * 32)
            turn = directory / 'turn-previous'
            turn.mkdir(parents=True)
            retained = {'session_id': 's', 'request_id': 'prior', 'status': 'interrupted',
                        'native_status': 'idle', 'text': 'original interruption'}
            idle = {'session_id': 's', 'request_id': 'prior', 'status': 'incomplete',
                    'incomplete_reason': 'idle_unfinished_assistant', 'native_status': 'idle', 'text': ''}
            live.atomic(directory / 'metadata.json', {
                'session_id': 's', 'current_request_id': 'prior', 'latest_turn': turn.name,
                'current_result': retained, 'worktree': str(root),
                'model': 'openai/example', 'reasoning': 'high', 'server_lifecycle': 'running'})
            task = 'next task'
            payload = {'agent': 'worker', 'variant': 'high', 'model': {'providerID': 'openai', 'modelID': 'example'},
                       'parts': [{'id': 'part', 'type': 'text', 'text': task,
                                  'metadata': {REQUEST_MARKER: 'next'}}]}
            api = mock.Mock()
            api.stage.return_value = ('next', payload)
            api.snapshot.return_value = idle
            api.message_absent.return_value = True
            mocks.enter_context(mock.patch.object(worker, 'STATE', root))
            mocks.enter_context(mock.patch.object(worker, 'validate_worktree'))
            mocks.enter_context(mock.patch.object(live, 'ensure_server'))
            mocks.enter_context(mock.patch.object(live, 'client', return_value=api))
            worker.credit_save(False, None)

            sync = worker.sync_directory

            def fail_final_projection(path):
                if path == turn and api.stage.called:
                    raise OSError('final prior projection sync failed')
                return sync(path)

            with (mock.patch.object(worker, 'sync_directory', side_effect=fail_final_projection),
                  self.assertRaisesRegex(ValueError, 'native dispatch was not sent')):
                live.send(directory, task, 'key')
            api.dispatch.assert_not_called()
            new_turn, = set(directory.glob('turn-*')) - {turn}
            saved = (new_turn / 'receipt.json').read_bytes()
            self.assertIn('staged_dispatch', json.loads(saved))
            self.assertEqual(live.read(directory)['current_result'], retained)

            api.message_absent.return_value = False
            with self.assertRaisesRegex(ValueError, 'prepared message is absent'):
                live.send(directory, task, 'key')
            api.message_absent.return_value = True
            for observation, expected in (
                    ({**idle, 'status': 'running', 'native_status': 'busy'}, 'idle terminal observation'),
                    ({**idle, 'request_id': 'other'}, 'idle terminal observation'),
                    ({**idle, 'status': 'complete', 'text': 'different outcome'}, 'native dispatch was not sent')):
                with self.subTest(observation=observation):
                    api.cancellation_snapshot.return_value = observation
                    with self.assertRaisesRegex(ValueError, expected):
                        live.send(directory, task, 'key')
                    self.assertEqual((new_turn / 'receipt.json').read_bytes(), saved)
                    self.assertEqual(live.read(directory)['current_result'], retained)
                    api.dispatch.assert_not_called()

            api.cancellation_snapshot.return_value = idle
            self.assertEqual(live.send(directory, task, 'key')['request_id'], 'next')
            api.message_absent.assert_called_with('s', 'next')
            api.cancellation_snapshot.assert_called_with('s', 'prior')
            api.stage.assert_called_once_with('s', task, 'openai/example', 'high')
            api.dispatch.assert_called_once_with('s', 'next', payload)
            self.assertEqual(json.loads((new_turn / 'receipt.json').read_bytes())['dispatch_status'], 'confirmed')
            self.assertEqual(json.loads((turn / 'status.json').read_bytes()), retained)
