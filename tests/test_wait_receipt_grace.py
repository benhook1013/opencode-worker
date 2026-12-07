"""Offline checks for request-scoped timeout receipt grace."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live


class WaitReceiptGrace(unittest.TestCase):
    def test_initial_lock_wait_shares_receipt_grace_deadline(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'native_status': 'idle', 'text': 'partial'}
        for release_at in (0.75, None):
            with self.subTest(release_at=release_at), tempfile.TemporaryDirectory() as root:
                directory = Path(root)
                live.atomic(directory / 'metadata.json', {
                    'session_id': 's', 'current_request_id': 'm', 'latest_turn': 'turn-one',
                    'current_result': interrupted,
                    'pending_timeout_cancellation': {'request_id': 'm', 'timeout_seconds': 2},
                })
                elapsed = 0
                with live.ExitStack() as owner:
                    owner.enter_context(live.locked(directory / 'control.lock'))

                    def owner_step(seconds):
                        nonlocal elapsed
                        elapsed += seconds
                        if release_at is not None and elapsed >= release_at:
                            owner.close()

                    with (mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                          mock.patch.object(live.time, 'sleep', side_effect=owner_step)):
                        result = live.wait_result(directory, interrupted, 'm')
                self.assertEqual(elapsed, live.WAIT_TIMEOUT_RECEIPT_SECONDS)
                self.assertEqual(result['status'], 'interrupted')
                self.assertEqual(result['text'], 'partial')
                self.assertTrue(result['timeout_attribution_unresolved'])
                self.assertNotIn('reason', result)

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

    def test_newer_exact_question_during_receipt_grace_returns_exit_three(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'native_status': 'idle', 'observed_boot_id': 'boot',
                       'observed_at_ns': 10, 'text': 'partial'}
        running = {**interrupted, 'status': 'running', 'native_status': 'busy', 'observed_at_ns': 20}
        question = {**running, 'status': 'needs_input', 'native_status': 'idle',
                    'observed_at_ns': 30, 'questions': [{'id': 'pending'}]}
        for result, expected_exit in ((question, 3),
                                      ({**question, 'questions': []}, 124),
                                      ({**question, 'request_id': 'other'}, 124)):
            with self.subTest(result=result), tempfile.TemporaryDirectory() as root:
                directory = Path(root) / ('a' * 32)
                directory.mkdir(mode=0o700)
                live.atomic(directory / 'metadata.json', {
                    'session_id': 's', 'current_request_id': 'm', 'latest_turn': 'turn-one',
                    'current_result': interrupted,
                    'pending_timeout_cancellation': {'request_id': 'm', 'timeout_seconds': 2},
                })
                elapsed = 0

                def owner_step(seconds):
                    nonlocal elapsed
                    elapsed += seconds
                    with live.locked(directory / 'control.lock', blocking=False):
                        live.update(directory, current_result=running)
                        live.update(directory, current_result=result)

                output = io.StringIO()
                with (mock.patch.object(live.batch, 'STATE', Path(root)),
                      mock.patch.object(live, 'status', return_value=interrupted),
                      mock.patch.object(live, 'client') as client,
                      mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                      mock.patch.object(live.time, 'sleep', side_effect=owner_step) as sleep,
                      redirect_stdout(output)):
                    self.assertEqual(live.main(['wait', directory.name]), expected_exit)
                client.assert_not_called()
                returned = json.loads(output.getvalue())
                self.assertEqual(returned['request_id'], 'm')
                if expected_exit == 3:
                    sleep.assert_called_once()
                    self.assertEqual(returned['status'], 'needs_input')
                    self.assertEqual(returned['questions'], [{'id': 'pending'}])
                    self.assertNotIn('timeout_attribution_unresolved', returned)
                else:
                    self.assertEqual(returned['status'], 'interrupted')
                    self.assertTrue(returned['timeout_attribution_unresolved'])
