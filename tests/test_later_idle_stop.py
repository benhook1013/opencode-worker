"""Supported graceful stops with positive, exact idle ordering evidence."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import live_worker as live


class LaterIdleStopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.turn = self.directory / 'turn-m'
        self.turn.mkdir()
        live.atomic(self.directory / 'settings.json', {'agent': {'worker': {'prompt': 'fixture'}}})
        self.meta = {'session_id': 's', 'current_request_id': 'm', 'latest_turn': self.turn.name,
                     'server_lifecycle': 'running', 'model': 'openai/gpt-6-luna', 'reasoning': 'high',
                     'allow_write': False, 'worktree': tmp.name, 'timeout_seconds': 2}
        live.atomic(self.directory / 'metadata.json', self.meta)

    def observations(self, epoch, *, legacy_active=False):
        base = {'session_id': 's', 'request_id': 'm', 'questions': [], **epoch}
        active = {**base, 'status': 'running', 'native_status': 'busy',
                  'observation_started_at_ns': 10, 'observed_at_ns': 20}
        idle = {**base, 'status': 'complete', 'native_status': 'idle',
                'observation_started_at_ns': 30, 'observed_at_ns': 40, 'text': 'Final result'}
        if legacy_active:
            del active['observation_started_at_ns']
        self.assertTrue(live.remember(self.directory, active))
        return idle

    def confirm_signal(self, expected):
        def signal(saved, kind, signum):
            self.assertEqual(saved['session_id'], 's')
            self.assertEqual(saved['current_request_id'], 'm')
            self.assertEqual(kind, 'owner')
            self.assertEqual(signum, live.signal.SIGTERM)
            retained = live.read(self.directory)
            self.assertEqual(retained['current_result'], expected)
            self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
            live.atomic(self.directory / 'metadata.json', {**retained, 'server_lifecycle': 'stopped'})
            return True
        return signal

    def test_controls_accept_a_later_idle_result_from_the_same_boot(self):
        idle = self.observations({'observed_boot_id': 'fixture-boot'}, legacy_active=True)
        api = mock.Mock()
        api.snapshot.return_value = idle
        args = Namespace(timeout=0, long_context=None, context_window=None, model_output_limit=None)
        with (mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'signal_owned', side_effect=self.confirm_signal(idle)) as stop,
              mock.patch.object(live.batch, 'config', return_value={'agent': {'worker': {}}}),
              mock.patch.object(live, 'live_settings', side_effect=lambda config, **kwargs: config)):
            live.configure_idle(self.directory, args)
        stop.assert_called_once()
        self.assertIsNone(live.read(self.directory)['timeout_seconds'])
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'stopped')

    def test_shutdown_accepts_a_later_idle_result_from_the_same_local_observer(self):
        idle = self.observations({'observed_boot_id': None, 'observed_local_issuer': live.local_observer_id()})
        api = mock.Mock()
        api.cancellation_status.return_value = 'idle'
        api.cancellation_snapshot.return_value = idle
        with mock.patch.object(live, 'signal_owned', side_effect=self.confirm_signal(idle)) as stop:
            live.finish_shutdown(self.directory, api, self.meta)
        stop.assert_called_once()
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'stopped')
