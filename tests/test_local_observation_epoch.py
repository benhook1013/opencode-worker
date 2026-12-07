"""The boot-ID fallback never compares observations made by another issuer."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import live_worker as live
import native_transport as transport


class LocalObservationEpochTests(unittest.TestCase):
    def test_same_observer_settles_later_exact_interruption_without_boot_id(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            turn = directory / 'turn-m'
            turn.mkdir()
            pending = {'request_id': 'm', 'timeout_seconds': 2}
            live.atomic(directory / 'metadata.json', {
                'session_id': 's', 'current_request_id': 'm', 'latest_turn': turn.name,
                'pending_timeout_cancellation': pending,
            })
            api = transport.NativeClient('http://127.0.0.1:1', 'fixture', directory)
            history = [
                {'info': {'id': 'm', 'role': 'user'}, 'parts': []},
                {'info': {'id': 'reply', 'role': 'assistant', 'parentID': 'm',
                          'error': {'name': 'MessageAbortedError'}},
                 'parts': [{'type': 'text', 'text': 'partial'}]},
            ]
            with (mock.patch.object(transport, 'boot_id', return_value=None),
                  mock.patch.object(transport.time, 'clock_gettime_ns', side_effect=[10, 15, 30]),
                  mock.patch.object(transport.time, 'monotonic_ns', side_effect=[20, 25, 40]),
                  mock.patch.object(api, '_snapshot_inputs',
                                    side_effect=[([], [], 'busy'), (history, [], 'idle'), (history, [], 'idle')])):
                active = api.snapshot('s', 'm')
                overlap = api.snapshot('s', 'm')
                later = api.snapshot('s', 'm')
            self.assertIsNone(active['observed_boot_id'])
            self.assertEqual(later['observed_local_issuer'], transport.local_observer_id())
            self.assertTrue(live.remember(directory, active))
            self.assertFalse(live.remember(directory, overlap))
            self.assertEqual(live.read(directory)['pending_timeout_cancellation'], pending)
            old_issuer = 'previous-observer'
            self.assertFalse(live.remember(directory, {**later, 'observed_local_issuer': old_issuer}))
            self.assertFalse(live.remember(directory, {**later, 'observed_local_issuer': None}))
            self.assertTrue(live.timeout_active_conflicts_with_interruption(
                {**active, 'observed_local_issuer': None}, later, live.read(directory)))
            self.assertTrue(live.remember(directory, later))
            meta = live.read(directory)
            self.assertIsNone(meta['pending_timeout_cancellation'])
            self.assertEqual(meta['request_cancellation'], pending)
            self.assertEqual(meta['current_result']['text'], 'partial')

    def test_bounded_snapshot_uses_caller_interval_not_child_observer(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '.')
        child = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                 'native_status': 'idle', 'questions': [], 'observed_boot_id': None,
                 'observed_local_issuer': 'child', 'observation_started_at_ns': 25, 'observed_at_ns': 30}
        with (mock.patch.object(api, '_cancellation_observation',
                               return_value={'result': dict(child), 'idle': None}),
              mock.patch.object(transport.time, 'monotonic_ns', side_effect=[20, 40])):
            observation = api.cancellation_snapshot('s', 'm')
        self.assertEqual(observation['observed_local_issuer'], transport.local_observer_id())
        self.assertEqual((observation['observation_started_at_ns'], observation['observed_at_ns']), (20, 40))
        self.assertEqual(live.result_outcome(observation), live.result_outcome(child))
