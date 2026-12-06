"""Offline checks for request-scoped timeout receipt grace."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live


class WaitReceiptGrace(unittest.TestCase):
    def test_newer_exact_running_during_receipt_grace_resumes_wait(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'native_status': 'idle', 'observed_boot_id': 'boot',
                       'observed_at_ns': 10, 'text': 'partial'}
        running = {**interrupted, 'status': 'running', 'native_status': 'busy',
                   'observed_at_ns': 20, 'text': 'working'}
        complete = {**interrupted, 'status': 'complete', 'observed_at_ns': 30, 'text': 'final'}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / 'turn-one').mkdir()
            live.atomic(directory / 'metadata.json', {
                'session_id': 's', 'current_request_id': 'm', 'latest_turn': 'turn-one',
                'current_result': interrupted,
                'pending_timeout_cancellation': {'request_id': 'm', 'timeout_seconds': 2},
            })
            api = mock.Mock()
            api.wait.return_value = complete
            elapsed = 0

            def owner_step(seconds):
                nonlocal elapsed
                elapsed += seconds
                with live.locked(directory / 'control.lock', blocking=False):
                    live.update(directory, current_result=running)

            with (mock.patch.object(live, 'status', side_effect=[interrupted, running]),
                  mock.patch.object(live, 'client', return_value=api),
                  mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                  mock.patch.object(live.time, 'sleep', side_effect=owner_step) as sleep):
                result = live.wait(directory)
            sleep.assert_called_once()
            api.wait.assert_called_once()
            self.assertEqual(api.wait.call_args.args, ('s', 'm'))
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['text'], 'final')
            self.assertNotIn('timeout_attribution_unresolved', result)
