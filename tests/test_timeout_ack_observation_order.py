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

    def test_unconfirmed_dispatch_keeps_its_result_and_provisional_ack(self):
        active = self.observation('running', 'busy', 30, 45)
        idle = self.observation('interrupted', 'idle', 10, 50)
        live.update(self.directory, current_result=idle, pending_dispatch=self.turn.name)
        self.retry(active)
        meta = live.read(self.directory)
        self.assertEqual(meta['pending_dispatch'], self.turn.name)
        self.assertEqual(meta['current_result'], idle)
        self.assertEqual(meta['pending_timeout_cancellation'], self.timeout)
        self.assertIsNone(meta.get('request_cancellation'))
        self.assertFalse((self.turn / 'status.json').exists())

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
