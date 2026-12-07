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
