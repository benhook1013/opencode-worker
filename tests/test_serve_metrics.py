"""Verify managed Serve status with only a mocked native child."""
import resource
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import live_worker as live


class ServeMetricsTest(unittest.TestCase):
    def test_exited_server_does_not_publish_owner_wide_child_peak(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            live.atomic(directory / 'metadata.json', {'worktree': root})
            child = mock.Mock(pid=1000)
            child.poll.return_value = 0
            with (mock.patch.object(live, 'checked_settings', return_value={}),
                  mock.patch.object(live.batch, 'environment', return_value={}),
                  mock.patch.object(live, 'server_password', return_value='fixture-only'),
                  mock.patch.object(live, 'process_identity', return_value=1),
                  mock.patch.object(live.os, 'getpgid', return_value=1000),
                  mock.patch.object(live.os, 'umask'),
                  mock.patch.object(live.signal, 'signal'),
                  mock.patch.object(live.subprocess, 'Popen', return_value=child),
                  mock.patch.object(resource, 'getrusage',
                                    return_value=SimpleNamespace(ru_maxrss=8192)) as ambient_usage):
                live.run_server(directory)
            child.wait.assert_called_once_with(timeout=5)
            child.terminate.assert_not_called()
            meta = live.read(directory)
            self.assertEqual(meta['server_lifecycle'], 'stopped')
            self.assertIsNone(meta['native_server_lifetime_peak_rss_kib'])
            ambient_usage.assert_not_called()
            live.update(directory, current_request_id='fixture', current_result={
                'request_id': 'fixture', 'status': 'complete', 'text': 'retained'})
            for observe in (live.status, live.wait):
                result = observe(directory)
                self.assertEqual(result['status'], 'complete')
                self.assertIsNone(result['native_server_lifetime_peak_rss_kib'])

    def test_owner_recovers_ack_after_best_effort_observer_write_fails(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            turn = directory / 'turn-live'
            turn.mkdir(mode=0o700)
            pending = {'request_id': 'm', 'timeout_seconds': 2}
            running = {'session_id': 's', 'request_id': 'm', 'status': 'running',
                       'native_status': 'busy', 'observed_boot_id': 'boot',
                       'observation_started_at_ns': 10, 'observed_at_ns': 20}
            final = {**running, 'status': 'interrupted', 'native_status': 'idle',
                     'observation_started_at_ns': 30, 'observed_at_ns': 40, 'text': 'retained final output'}
            live.atomic(directory / 'metadata.json', {
                'worktree': root, 'session_id': 's', 'current_request_id': 'm',
                'latest_turn': turn.name, 'timeout_seconds': 2, 'submitted_at': 0,
            })
            live.atomic(turn / 'receipt.json', {'request_id': 'm', 'dispatch_status': 'confirmed'})
            child = mock.Mock(pid=1000)
            child.poll.return_value = None
            api = mock.Mock()
            api.abort.return_value = True
            api.cancellation_snapshot.side_effect = [running, running]
            faults = []
            save = live.atomic

            def transient_store(path, data):
                if path == directory / 'metadata.json':
                    if data.get('pending_timeout_cancellation') == pending and not faults:
                        faults.append('receipt')
                        raise OSError('temporary receipt storage failure')
                    if data.get('observer_state') == 'degraded' and faults == ['receipt']:
                        self.assertIsNone(live.read(directory).get('request_cancellation'))
                        self.assertIsNone(live.read(directory).get('pending_timeout_cancellation'))
                        self.assertTrue(live.timeout_receipt_occupied(directory))
                        faults.append('observer')
                        raise OSError('temporary observer storage failure')
                return save(path, data)

            def launch(*args, **kwargs):
                kwargs['stdout'].write(b'opencode server listening on http://127.0.0.1:1\n')
                kwargs['stdout'].flush()
                return child

            def native_final():
                after_ack = live.read(directory)
                self.assertEqual(after_ack.get('pending_timeout_cancellation'), pending)
                self.assertIsNone(after_ack.get('request_cancellation'))
                child.poll.return_value = 0
                return final

            api.snapshot.side_effect = lambda *_: native_final() if faults else running
            with (mock.patch.object(live.batch, 'STATE', directory.parent),
                  mock.patch.object(live, 'atomic', side_effect=transient_store),
                  mock.patch.object(live, 'checked_settings', return_value={}),
                  mock.patch.object(live.batch, 'environment', return_value={}),
                  mock.patch.object(live, 'server_password', return_value='fixture-only'),
                  mock.patch.object(live, 'process_identity', return_value=1),
                  mock.patch.object(live, 'owner_events', return_value=iter([{'type': 'observer.tick'}])),
                  mock.patch.object(live, 'client', return_value=api),
                  mock.patch.object(live.os, 'getpgid', return_value=1000),
                  mock.patch.object(live.os, 'umask'),
                  mock.patch.object(live.signal, 'signal'),
                  mock.patch.object(live.time, 'sleep'),
                  mock.patch.object(live.subprocess, 'Popen', side_effect=launch)):
                live.run_server(directory)
            self.assertEqual(faults, ['receipt', 'observer'])
            api.abort.assert_called_once_with('s')
            self.assertEqual(api.snapshot.call_count, 2)
            child.terminate.assert_not_called()
            retained = live.read(directory)
            self.assertIsNone(retained.get('server_error'))
            self.assertEqual(retained['request_cancellation'], pending)
            self.assertEqual(retained['current_result']['reason'], 'timeout')
            self.assertEqual(retained['current_result']['text'], final['text'])
            self.assertFalse(live.timeout_receipt_occupied(directory))
