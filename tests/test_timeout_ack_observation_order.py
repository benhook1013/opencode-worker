"""An interrupted assistant does not prove the native request has stopped."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import live_worker as live


class TimeoutAckObservationOrder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.turn = self.directory / 'turn-exact'
        self.turn.mkdir()
        self.timeout = {'request_id': 'm', 'timeout_seconds': 2}
        live.atomic(self.directory / 'metadata.json', {
            'session_id': 's', 'current_request_id': 'm', 'latest_turn': self.turn.name,
            'timeout_seconds': 2, 'submitted_at': time.time() - 10,
        })

    @staticmethod
    def observation(status, native, start, end):
        return {'session_id': 's', 'request_id': 'm', 'status': status, 'native_status': native, 'text': 'partial',
                'observed_boot_id': 'test-boot', 'observation_started_at_ns': start, 'observed_at_ns': end}

    def retry(self, result):
        live.retry_timeout_ack(self.directory, {'session_id': 's', 'request_id': 'm', 'turn': self.turn.name,
                                               'timeout_seconds': 2, 'active_interruption': result})

    def assert_active_pending(self, active):
        latest = live.read(self.directory)
        self.assertEqual(latest['pending_timeout_cancellation'], self.timeout)
        self.assertIsNone(latest.get('request_cancellation'))
        self.assertEqual(latest['current_result'], active)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), active)

    def test_failed_ack_save_retries_with_exact_active_interruption_and_keeps_deadline_enforced(self):
        for native in ('busy', 'retry'):
            with self.subTest(native=native):
                idle = self.observation('interrupted', 'idle', 10, 20)
                active = self.observation('interrupted', native, 30, 40)
                live.update(self.directory, current_result=idle, pending_timeout_cancellation=None,
                            request_cancellation=None)
                save = live.atomic

                def fail_metadata(path, data):
                    if path == self.directory / 'metadata.json':
                        raise OSError('ACK save failed')
                    return save(path, data)

                with mock.patch.object(live, 'atomic', side_effect=fail_metadata):
                    with self.assertRaisesRegex(OSError, 'ACK save failed'):
                        self.retry(active)
                self.assertEqual(live.read(self.directory)['current_result'], idle)
                self.retry(active)
                self.assert_active_pending(active)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = active
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')
                api.abort.assert_called_once_with('s')
                self.assert_active_pending(active)

    def test_overlap_and_equal_completion_stamps_cannot_settle_active_ack(self):
        for active_end in (45, 50):
            with self.subTest(active_end=active_end):
                idle = self.observation('interrupted', 'idle', 10, 50)
                active = self.observation('running', 'busy', 30, active_end)
                live.update(self.directory, current_result=idle, pending_timeout_cancellation=None,
                            request_cancellation=None)
                self.retry(active)
                self.assert_active_pending(active)
                self.assertFalse(live.remember(self.directory, idle))
                self.assert_active_pending(active)
                settled = self.observation('interrupted', 'idle', 51, 60)
                self.assertTrue(live.remember(self.directory, settled))
                latest = live.read(self.directory)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_manual_abort_reconciliation_does_not_attribute_overlapping_idle(self):
        active = self.observation('interrupted', 'retry', 30, 45)
        idle = self.observation('interrupted', 'idle', 10, 50)
        live.update(self.directory, current_result=idle)
        self.retry(active)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = idle
        with live.locked(self.directory / 'control.lock'):
            live.reconcile_timeout_before_manual_abort(self.directory, api, 's', 'm')
        api.cancellation_snapshot.assert_called_once_with('s', 'm')
        self.assert_active_pending(active)

    def test_disjoint_later_idle_observation_still_settles(self):
        active = self.observation('running', 'retry', 10, 20)
        idle = self.observation('interrupted', 'idle', 21, 30)
        live.update(self.directory, current_result=idle)
        self.retry(active)
        latest = live.read(self.directory)
        self.assertIsNone(latest['pending_timeout_cancellation'])
        self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_newer_activity_is_retained_with_ack_but_never_replaces_a_settled_result(self):
        old = self.observation('running', 'busy', 10, 20)
        active = self.observation('running', 'busy', 30, 45)
        live.update(self.directory, current_result=old)
        self.retry(active)
        self.assert_active_pending(active)

        complete = self.observation('complete', 'idle', 21, 25)
        live.update(self.directory, current_result=complete, pending_timeout_cancellation=None)
        with live.locked(self.directory / 'metadata.lock'):
            meta = live.read(self.directory)
            meta['pending_timeout_cancellation'] = self.timeout
            live.commit_retained_timeout(self.directory, meta, active_observation=active)
        latest = live.read(self.directory)
        self.assertEqual(latest['current_result'], complete)
        self.assertIsNone(latest['pending_timeout_cancellation'])

    def test_unconfirmed_dispatch_retains_activity_without_confirming_or_settling_ack(self):
        active = self.observation('running', 'busy', 30, 45)
        queued = self.observation('queued', 'idle', 10, 20)
        pending = {'request_id': 'm', 'dispatch_status': 'pending'}
        receipt = self.turn / 'receipt.json'
        live.atomic(receipt, pending)
        live.update(self.directory, current_result=queued, pending_dispatch=self.turn.name)
        self.retry(active)
        self.assert_active_pending(active)
        self.assertEqual(live.read(self.directory)['pending_dispatch'], self.turn.name)
        self.assertEqual(json.loads(receipt.read_text()), pending)

        # A distinct later observation can confirm and settle this exact request.
        later_idle = {**self.observation('interrupted', 'idle', 51, 60),
                      'execution_observed': True}
        self.assertTrue(live.remember(self.directory, later_idle))
        latest = live.read(self.directory)
        self.assertIsNone(latest['pending_dispatch'])
        self.assertIsNone(latest['pending_timeout_cancellation'])
        self.assertEqual(latest['request_cancellation'], self.timeout)
        self.assertEqual(json.loads(receipt.read_text())['dispatch_confirmation'], 'native_execution')

    def test_current_boot_idle_can_settle_previous_boot_activity(self):
        active = self.observation('running', 'busy', 100, 130)
        idle = {**self.observation('interrupted', 'idle', 1, 5), 'observed_boot_id': 'new-boot'}
        live.update(self.directory, current_result=active, pending_timeout_cancellation=self.timeout)
        with mock.patch.object(live, 'boot_id', return_value='new-boot'):
            self.assertTrue(live.remember(self.directory, idle))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_busy_failure_blocks_overlapping_interruption_but_later_idle_failure_stays_failure(self):
        for native in ('busy', 'retry'):
            with self.subTest(native=native):
                active = self.observation('failed', native, 30, 45)
                idle = self.observation('interrupted', 'idle', 10, 50)
                live.update(self.directory, current_result=active, pending_timeout_cancellation=self.timeout,
                            request_cancellation=None)
                self.assertFalse(live.remember(self.directory, idle))
                self.assertEqual(live.read(self.directory)['current_result'], active)
                self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], self.timeout)

                final_failure = self.observation('failed', 'idle', 51, 60)
                self.assertTrue(live.remember(self.directory, final_failure))
                latest = live.read(self.directory)
                self.assertEqual(latest['current_result'], final_failure)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertIsNone(latest['request_cancellation'])

                live.update(self.directory, current_result=active, pending_timeout_cancellation=self.timeout)
                settled = self.observation('interrupted', 'idle', 51, 60)
                self.assertTrue(live.remember(self.directory, settled))
                self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_ack_retry_retains_exact_active_failure_until_idle_is_proven(self):
        for native in ('busy', 'retry'):
            with self.subTest(native=native):
                active = self.observation('failed', native, 30, 45)
                queued = {'session_id': 's', 'request_id': 'm', 'status': 'queued', 'text': ''}
                live.update(self.directory, current_result=queued, pending_timeout_cancellation=None,
                            request_cancellation=None)
                self.retry(active)
                self.assert_active_pending(active)

                settled = self.observation('interrupted', 'idle', 51, 60)
                self.assertTrue(live.remember(self.directory, settled))
                latest = live.read(self.directory)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_pre_abort_snapshot_activity_invalidates_a_concurrent_stale_idle_receipt(self):
        idle = self.observation('interrupted', 'idle', 10, 20)
        active = self.observation('running', 'busy', 30, 40)
        live.update(self.directory, current_result=None, pending_timeout_cancellation=self.timeout)
        api = mock.Mock()

        def snapshot(session, request):
            self.assertEqual((session, request), ('s', 'm'))
            # The observer retains an exact idle result while the native read is
            # in flight, before the owner locks and commits the ACK.
            live.update(self.directory, current_result=idle)
            return active

        api.cancellation_snapshot.side_effect = snapshot
        with live.locked(self.directory / 'control.lock'):
            live.reconcile_timeout_before_manual_abort(self.directory, api, 's', 'm')
        self.assert_active_pending(active)
        api.abort.assert_not_called()

        settled = self.observation('interrupted', 'idle', 41, 50)
        self.assertTrue(live.remember(self.directory, settled))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_unwritten_ack_cannot_use_idle_interruption_overlapping_retained_activity(self):
        active = self.observation('interrupted', 'busy', 30, 45)
        idle = self.observation('interrupted', 'idle', 10, 50)
        self.assertTrue(live.remember(self.directory, active))
        with closing(live.TimeoutReceiptRetry(self.directory)) as retry:
            retry.evidence = {'session_id': 's', 'request_id': 'm', 'turn': self.turn.name,
                              'timeout_seconds': 2, 'result': idle}
            self.assertFalse(live.remember(self.directory, idle, timeout_retry=retry.evidence))
            unchanged = live.read(self.directory)
            self.assertEqual(unchanged['current_result'], active)
            self.assertIsNone(unchanged.get('pending_timeout_cancellation'))
            self.assertIsNone(unchanged.get('request_cancellation'))

            api = mock.Mock()
            api.cancellation_snapshot.return_value = idle
            self.assertFalse(live.retry_deadline_evidence(self.directory, api, 's', unchanged, retry))
            self.assert_active_pending(active)
            api.abort.assert_not_called()

            settled = self.observation('interrupted', 'idle', 51, 60)
            self.assertTrue(live.remember(self.directory, settled))
            latest = live.read(self.directory)
            self.assertIsNone(latest['pending_timeout_cancellation'])
            self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_timeout_retains_pre_abort_activity_when_confirmation_is_unavailable(self):
        active = self.observation('running', 'busy', 30, 45)
        overlap = self.observation('interrupted', 'idle', 10, 50)
        disjoint = self.observation('interrupted', 'idle', 51, 60)
        for retained in (overlap, disjoint):
            with self.subTest(retained=retained):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [active, OSError('Confirmation unavailable')]

                def abort(session):
                    self.assertEqual(session, 's')
                    self.assertTrue(live.remember(self.directory, retained))
                    return True

                api.abort.side_effect = abort
                live.enforce_timeout(self.directory, api, 's')
                api.abort.assert_called_once_with('s')
                if retained is overlap:
                    self.assert_active_pending(active)
                    self.assertFalse(live.remember(self.directory, overlap))
                    self.assertTrue(live.remember(self.directory, disjoint))
                latest = live.read(self.directory)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_ack_preserves_first_active_receipt_against_late_overlap(self):
        active = self.observation('running', 'busy', 30, 45)
        overlap = self.observation('interrupted', 'idle', 10, 50)
        settled = self.observation('interrupted', 'idle', 51, 60)
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.side_effect = [active, OSError('Confirmation unavailable')]
        self.assertIsNone(live.read(self.directory).get('current_result'))

        live.enforce_timeout(self.directory, api, 's')

        api.abort.assert_called_once_with('s')
        self.assertFalse(live.remember(self.directory, overlap))
        self.assert_active_pending(active)
        self.assertTrue(live.remember(self.directory, settled))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_failed_ack_saves_active_fallback_without_a_saved_result(self):
        overlap = self.observation('interrupted', 'idle', 19, 50)
        later_active = self.observation('running', 'retry', 30, 45)
        first_busy = self.observation('running', 'busy', 10, 18)
        settled = self.observation('interrupted', 'idle', 51, 60)
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.side_effect = [first_busy, OSError('Confirmation unavailable'), later_active]
        save = live.atomic

        def fail_metadata(path, data):
            if path == self.directory / 'metadata.json' and data.get('pending_timeout_cancellation'):
                raise OSError('ACK save failed')
            return save(path, data)

        with closing(live.TimeoutReceiptRetry(self.directory)) as retry:
            with mock.patch.object(live, 'atomic', side_effect=fail_metadata):
                with self.assertRaisesRegex(OSError, 'ACK save failed'):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(retry.evidence['result'])
                with self.assertRaisesRegex(OSError, 'ACK save failed'):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(retry.evidence.get('active_interruption'), later_active)
                self.assertIsNone(retry.evidence['result'])
            self.assertTrue(live.remember(self.directory, overlap))
            live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
            self.assert_active_pending(later_active)
            self.assertIsNone(retry.evidence)
            self.assertEqual(api.abort.call_count, 2)

        self.assertTrue(live.remember(self.directory, settled))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_ordinary_overlap_does_not_replace_retained_active_evidence(self):
        active = self.observation('running', 'busy', 30, 45)
        overlap = self.observation('interrupted', 'idle', 10, 50)
        disjoint = self.observation('interrupted', 'idle', 51, 60)
        self.assertTrue(live.remember(self.directory, active))
        self.assertFalse(live.remember(self.directory, overlap))
        latest = live.read(self.directory)
        self.assertEqual(latest['current_result'], active)
        self.assertIsNone(latest.get('pending_timeout_cancellation'))
        self.assertTrue(live.remember(self.directory, disjoint))
        latest = live.read(self.directory)
        self.assertEqual(latest['current_result'], disjoint)
        self.assertIsNone(latest.get('request_cancellation'))

    def test_ack_retains_running_after_older_queue_without_overwriting_newer_results(self):
        queued = self.observation('queued', 'idle', 1, 5)
        active = self.observation('running', 'busy', 20, 30)
        overlap = self.observation('interrupted', 'idle', 15, 35)
        settled = self.observation('interrupted', 'idle', 36, 50)
        newer_queue = self.observation('queued', 'idle', 36, 50)
        completed = self.observation('complete', 'idle', 36, 50)
        for retained in (queued, newer_queue, completed):
            with self.subTest(retained=retained):
                live.update(self.directory, current_result=queued,
                            pending_timeout_cancellation=None, request_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [active, OSError('Confirmation unavailable')]

                def abort(session):
                    self.assertEqual(session, 's')
                    if retained is not queued:
                        self.assertTrue(live.remember(self.directory, retained))
                    return True

                api.abort.side_effect = abort
                live.enforce_timeout(self.directory, api, 's')
                api.abort.assert_called_once_with('s')
                if retained is not queued:
                    self.assertEqual(live.read(self.directory)['current_result'], retained)
                    continue
                self.assert_active_pending(active)
                self.assertFalse(live.remember(self.directory, overlap))
                self.assert_active_pending(active)
                self.assertTrue(live.remember(self.directory, settled))
                self.assertEqual(live.read(self.directory)['request_cancellation'], self.timeout)

    def test_pending_ack_retains_newer_exact_running_after_busy_interruption(self):
        initial = self.observation('interrupted', 'busy', 10, 20)
        active = self.observation('running', 'retry', 30, 40)
        overlap = self.observation('interrupted', 'idle', 35, 42)
        settled = self.observation('interrupted', 'idle', 43, 50)
        for method in (live.remember, None):
            with self.subTest(path='remember' if method else 'ack_commit'):
                live.update(self.directory, current_result=initial,
                            pending_timeout_cancellation=self.timeout, request_cancellation=None)
                if method:
                    self.assertTrue(method(self.directory, active))
                else:
                    self.retry(active)
                self.assert_active_pending(active)
                self.assertFalse(live.remember(self.directory, overlap))
                self.assert_active_pending(active)
                self.assertTrue(live.remember(self.directory, settled))
                latest = live.read(self.directory)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertEqual(latest['request_cancellation'], self.timeout)

    def test_question_before_deadline_abort_protects_receipt_without_dispatch_proof(self):
        question = {**self.observation('needs_input', 'idle', 30, 45),
                    'questions': [{'id': 'pending'}], 'execution_observed': True}
        overlap = self.observation('interrupted', 'idle', 10, 50)
        disjoint = self.observation('interrupted', 'idle', 51, 60)
        for retained in (overlap, disjoint):
            with self.subTest(retained=retained):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [question, OSError('Confirmation unavailable')]

                def abort(session):
                    self.assertEqual(session, 's')
                    self.assertTrue(live.remember(self.directory, retained))
                    return True

                api.abort.side_effect = abort
                with mock.patch.object(live, 'confirm_dispatch') as confirm:
                    live.enforce_timeout(self.directory, api, 's')
                    confirm.assert_not_called()
                api.abort.assert_called_once_with('s')
                if retained is overlap:
                    self.assert_active_pending(question)
                    self.assertFalse(live.remember(self.directory, overlap))
                    self.assertTrue(live.remember(self.directory, disjoint))
                latest = live.read(self.directory)
                self.assertIsNone(latest['pending_timeout_cancellation'])
                self.assertEqual(latest['request_cancellation'], self.timeout)
