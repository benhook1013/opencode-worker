"""Exact pending questions and new activity invalidate stale timeout settlement."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live


class TimeoutQuestionRetryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.turn = self.directory / 'turn-exact'
        self.turn.mkdir()
        self.ack = {'request_id': 'm', 'timeout_seconds': 2}
        live.atomic(self.directory / 'metadata.json', {
            'session_id': 's', 'current_request_id': 'm', 'latest_turn': self.turn.name,
        })

    def evidence(self, result):
        return {'session_id': 's', 'request_id': 'm', 'turn': self.turn.name, 'timeout_seconds': 2,
                'result': result}

    @staticmethod
    def observation(status, native, start, end):
        return {'session_id': 's', 'request_id': 'm', 'status': status, 'native_status': native,
                'observed_boot_id': 'boot', 'observation_started_at_ns': start, 'observed_at_ns': end}

    def test_idle_question_blocks_overlapping_timeout_but_later_idle_still_settles(self):
        question = {**self.observation('needs_input', 'idle', 30, 45),
                    'questions': [{'question': 'Continue?'}]}
        idle = self.observation('interrupted', 'idle', 10, 50)
        for durable in (False, True):
            with self.subTest(durable=durable):
                live.update(self.directory, current_result=question, request_cancellation=None,
                            pending_timeout_cancellation=self.ack if durable else None)
                self.assertFalse(live.remember(self.directory, idle,
                                               timeout_retry=None if durable else self.evidence(idle)))
                self.assertEqual(live.read(self.directory)['current_result'], question)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
        live.update(self.directory, pending_timeout_cancellation=self.ack)
        later = self.observation('interrupted', 'idle', 51, 60)
        self.assertTrue(live.remember(self.directory, later))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.ack)

    def test_remember_replaces_unsettled_busy_interruption_with_newer_exact_question(self):
        busy = self.observation('interrupted', 'busy', 10, 20)
        question = {**self.observation('needs_input', 'idle', 30, 45), 'questions': [{'id': 'q'}]}
        live.update(self.directory, current_result=busy, pending_timeout_cancellation=self.ack)
        for invalid in ({**question, 'request_id': 'other'}, {**question, 'session_id': 'other'},
                        {**question, 'observed_at_ns': 19}, {**question, 'questions': []}):
            live.remember(self.directory, invalid)
            self.assertEqual(live.read(self.directory)['current_result'], busy)
        self.assertTrue(live.remember(self.directory, question))
        latest = live.read(self.directory)
        self.assertEqual(latest['current_result'], question)
        self.assertEqual(latest['pending_timeout_cancellation'], self.ack)
        self.assertIsNone(latest.get('request_cancellation'))

    def test_wait_uses_active_overlap_retained_by_timeout_commit(self):
        idle = self.observation('interrupted', 'idle', 10, 50)
        active = self.observation('running', 'busy', 30, 45)
        later_idle = self.observation('interrupted', 'idle', 51, 60)
        for during_grace in (False, True):
            with self.subTest(during_grace=during_grace):
                live.update(self.directory, current_result=idle, request_cancellation=None,
                            pending_timeout_cancellation=self.ack)
                elapsed = 0

                def reconcile():
                    with live.locked(self.directory / 'metadata.lock'):
                        meta = live.read(self.directory)
                        live.commit_retained_timeout(self.directory, meta, active_observation=active)

                def owner_step(seconds):
                    nonlocal elapsed
                    if not elapsed:
                        reconcile()
                    elapsed += seconds

                if not during_grace:
                    reconcile()
                with (mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                      mock.patch.object(live.time, 'sleep', side_effect=owner_step)):
                    result = live.wait_result(self.directory, idle, 'm')
                self.assertEqual(result['status'], 'running')
                self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], self.ack)
                self.assertEqual(live.wait_result(self.directory, later_idle, 'm')['status'], 'interrupted')
                self.assertTrue(live.remember(self.directory, later_idle))
                self.assertEqual(live.read(self.directory)['request_cancellation'], self.ack)

    def test_failed_saved_receipt_drops_interruption_if_fallback_observes_activity(self):
        stale = self.observation('interrupted', 'idle', 10, 50)
        active = self.observation('running', 'busy', 30, 45)
        live.update(self.directory, current_result=stale)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = active
        save = live.atomic

        def fail_metadata(path, data):
            if path == self.directory / 'metadata.json':
                raise OSError('receipt save failed')
            return save(path, data)

        with closing(live.TimeoutReceiptRetry(self.directory)) as retry:
            retry.evidence = self.evidence(stale)
            with mock.patch.object(live, 'atomic', side_effect=fail_metadata):
                with self.assertRaisesRegex(OSError, 'receipt save failed'):
                    live.retry_deadline_evidence(self.directory, api, 's', live.read(self.directory), retry)
            api.abort.assert_called_once_with('s')
            self.assertIsNone(retry.evidence['result'])
            self.assertEqual(retry.evidence['active_interruption'], active)
            self.assertFalse(live.retry_deadline_evidence(self.directory, api, 's', live.read(self.directory), retry))

        latest = live.read(self.directory)
        self.assertEqual(latest['pending_timeout_cancellation'], self.ack)
        self.assertIsNone(latest.get('request_cancellation'))
        self.assertEqual(latest['current_result'], active)
        api.abort.assert_called_once_with('s')
        self.assertFalse(live.remember(self.directory, stale))
        later = self.observation('interrupted', 'idle', 51, 60)
        self.assertTrue(live.remember(self.directory, later))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.ack)

    def test_saved_uncontested_receipt_retries_without_another_native_call(self):
        idle = self.observation('interrupted', 'idle', 51, 60)
        api = mock.Mock()
        with closing(live.TimeoutReceiptRetry(self.directory)) as retry:
            retry.evidence = self.evidence(idle)
            self.assertFalse(live.retry_deadline_evidence(self.directory, api, 's', live.read(self.directory), retry))
        self.assertEqual(live.read(self.directory)['request_cancellation'], self.ack)
        api.cancellation_snapshot.assert_not_called()
        api.abort.assert_not_called()

    def test_wait_uses_authoritative_activity_without_timeout_grace(self):
        running = self.observation('running', 'busy', 30, 45)
        question = {**running, 'status': 'needs_input', 'native_status': 'idle',
                    'questions': [{'id': 'pending'}]}
        idle = self.observation('interrupted', 'idle', 10, 50)
        later_idle = self.observation('interrupted', 'idle', 51, 60)
        for active in (running, question):
            with self.subTest(status=active['status']):
                live.update(self.directory, current_result=active, pending_timeout_cancellation=None,
                            request_cancellation=None)
                with mock.patch.object(live, 'await_timeout_receipt') as grace:
                    result = live.wait_result(self.directory, idle, 'm')
                    self.assertEqual(result['status'], active['status'])
                    self.assertEqual(result.get('questions'), active.get('questions'))
                    self.assertEqual(live.wait_result(self.directory, later_idle, 'm')['status'], 'interrupted')
                grace.assert_not_called()

    def test_wait_selects_overlapping_activity_with_claim_only(self):
        idle = self.observation('interrupted', 'idle', 10, 50)
        running = self.observation('running', 'busy', 30, 45)
        question = {**running, 'status': 'needs_input', 'native_status': 'idle',
                    'questions': [{'id': 'pending'}]}
        later_idle = self.observation('interrupted', 'idle', 51, 60)
        for active in (running, question):
            for during_grace in (False, True):
                with self.subTest(status=active['status'], during_grace=during_grace):
                    live.update(self.directory, current_result=idle if during_grace else active,
                                pending_timeout_cancellation=None, request_cancellation=None)
                    elapsed = 0

                    def owner_step(seconds):
                        nonlocal elapsed
                        if not elapsed:
                            live.update(self.directory, current_result=active)
                        elapsed += seconds

                    with closing(live.TimeoutReceiptRetry(self.directory)) as retry, retry.attempt() as error:
                        self.assertIsNone(error)
                        self.assertTrue(live.timeout_receipt_occupied(self.directory))
                        with (mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                              mock.patch.object(live.time, 'sleep', side_effect=owner_step)):
                            result = live.wait_result(self.directory, idle, 'm')
                            self.assertEqual(result['status'], active['status'])
                            self.assertNotIn('timeout_attribution_unresolved', result)
                            self.assertIsNone(live.read(self.directory).get('pending_timeout_cancellation'))
                            self.assertEqual(live.wait_result(self.directory, later_idle, 'm')['status'], 'interrupted')
