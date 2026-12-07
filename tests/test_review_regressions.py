"""Regression coverage for the latest hosted review, without live provider access."""
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import URLError
import cli_router
import install
import live_worker as live
import native_transport as transport
import worker


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / ('a' * 32)
        self.directory.mkdir(mode=0o700)
        self.turn = self.directory / 'turn-one'
        self.turn.mkdir()
        live.atomic(self.directory / 'metadata.json', {'backend': 'native-server', 'session_id': 's',
            'current_request_id': 'm', 'latest_turn': self.turn.name, 'worktree': str(self.root / 'project'),
            'model': 'openai/gpt-6-luna', 'reasoning': 'high', 'server_lifecycle': 'running'})
        (self.root / 'project').mkdir()

    def publish_stopped_while_signalling(self):
        meta = live.read(self.directory)
        live.atomic(self.directory / 'metadata.json', {**meta, 'server_lifecycle': 'stopped'})

    def test_wait_recovers_retained_result_when_backend_stops_before_connect(self):
        api = mock.Mock()
        def bounded_wait(*args, **kwargs):
            self.assertEqual(kwargs['timeout'], 5)
            live.update(self.directory, current_result={'status': 'complete', 'request_id': 'm', 'text': 'retained'})
            return {'status': 'running', 'request_id': 'm', 'wait_timed_out': True}
        api.wait.side_effect = bounded_wait
        with mock.patch.object(live, 'client', return_value=api), mock.patch.object(live, 'status', side_effect=[{'status': 'running'}, {'status': 'complete', 'request_id': 'm', 'text': 'retained'}]):
            self.assertEqual(live.wait(self.directory)['text'], 'retained')

    def test_wait_timeout_surfaces_request_supersession(self):
        api = mock.Mock()
        def bounded_wait(*args, **kwargs):
            self.assertEqual(kwargs['timeout'], 5)
            live.update(self.directory, current_request_id='new')
            return {'status': 'running', 'wait_timed_out': True}
        api.wait.side_effect = bounded_wait
        with mock.patch.object(live, 'client', return_value=api), mock.patch.object(live, 'status', return_value={'status': 'running'}):
            self.assertEqual(live.wait(self.directory, 'm')['status'], 'superseded')

    def test_worktree_traversal_skips_only_unsearchable_permission_denial(self):
        project = self.root / 'project'
        def walk(*args, **kwargs):
            kwargs['onerror'](PermissionError(13, 'denied', str(project / 'private')))
            return iter(())
        with mock.patch.object(worker.os, 'walk', side_effect=walk), mock.patch.object(worker.os, 'access', return_value=False):
            self.assertEqual(worker.validate_worktree(project), project)
        with mock.patch.object(worker.os, 'walk', side_effect=walk), mock.patch.object(worker.os, 'access', return_value=True):
            with self.assertRaisesRegex(ValueError, 'Cannot validate'):
                worker.validate_worktree(project)

    def test_private_directory_stops_at_existing_foreign_ancestor(self):
        original = Path.stat
        def info(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path == self.root.parent:
                return mock.Mock(st_uid=os.getuid() + 1)
            return result
        with mock.patch.object(Path, 'stat', info), mock.patch.object(worker, 'sync_directory') as sync:
            worker.private_dir(self.directory)
        self.assertEqual(sync.call_args_list, [mock.call(self.root)])

    def test_wait_reobserves_newer_nonterminal_result_on_same_cursor(self):
        with mock.patch.object(live, 'wait_once', side_effect=[{'status': 'running'}, {'status': 'complete'}]) as observe:
            self.assertEqual(live.wait(self.directory)['status'], 'complete')
            self.assertEqual(observe.call_args_list, [mock.call(self.directory, 'm')] * 2)

    def test_reconnect_snapshot_failure_retries_until_terminal(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        with mock.patch.object(api, 'events', side_effect=lambda: (x for x in ())), mock.patch.object(api, 'snapshot', side_effect=[ConnectionError('offline'), {'status': 'complete'}]), mock.patch.object(transport.time, 'sleep'):
            self.assertEqual(api.wait('s', 'm', timeout=1)['status'], 'complete')

    def test_reconnect_snapshot_failure_preserves_deadline(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        with mock.patch.object(api, 'events', side_effect=lambda: (x for x in ())), mock.patch.object(api, 'snapshot', side_effect=ConnectionError('offline')):
            self.assertTrue(api.wait('s', 'm', timeout=0.01)['wait_timed_out'])

    def test_durable_text_syncs_file_before_parent(self):
        events = []
        with mock.patch.object(worker.os, 'fsync', side_effect=lambda fd: events.append('file')), mock.patch.object(worker, 'sync_directory', side_effect=lambda path: events.append(path)):
            worker.durable_text(self.turn / 'result.txt', 'done')
        self.assertEqual(events, ['file', self.turn])
        self.assertEqual((self.turn / 'result.txt').read_text(), 'done')

    def test_resume_clears_old_failure_diagnostics_before_launch(self):
        args, key = self.batch_args()
        args.action, args.run_id = 'resume', self.directory.name
        live.update(self.directory, allow_write=False, failure_reason='old', launch_error='old', credit_exhaustion_reason='old')
        def launch(*a, **k):
            record = live.read(self.directory)
            for field in ('failure_reason', 'launch_error', 'credit_exhaustion_reason'):
                self.assertNotIn(field, record)
            raise OSError('fixture')
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(worker, 'KEY', key), mock.patch.object(worker.subprocess, 'Popen', side_effect=launch):
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaises(OSError): worker.execute(args)

    def test_managed_result_is_durable_before_terminal_metadata(self):
        events = []
        atomic = live.atomic
        def tracked(path, value):
            if path.name == 'metadata.json':
                events.append('metadata')
            return atomic(path, value)
        with mock.patch.object(live.batch, 'durable_text', side_effect=lambda path, text: events.append('durable-result')), mock.patch.object(live, 'atomic', side_effect=tracked):
            live.remember(self.directory, {'request_id': 'm', 'status': 'complete', 'text': 'done'})
        self.assertEqual(events, ['durable-result', 'metadata'])

    def test_option_first_resume_routes_to_managed(self):
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(cli_router.live, 'main', return_value=0) as route:
            args = ['resume', '--task-file', 'task.txt', self.directory.name]
            self.assertEqual(cli_router.main(args), 0)
            route.assert_called_once_with(args)

    def test_stop_commands_reject_legacy_batch_without_success(self):
        live.update(self.directory, backend='batch', status='running')
        for command in ('cancel', 'shutdown'):
            with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(cli_router.live, 'main') as route:
                with self.assertRaisesRegex(ValueError, 'unsupported for legacy batch'):
                    cli_router.main([command, self.directory.name])
                route.assert_not_called()
            self.assertEqual(live.read(self.directory)['status'], 'running')

    def test_stop_commands_route_managed_backends(self):
        for command in ('cancel', 'shutdown'):
            with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(cli_router.live, 'main', return_value=0) as route:
                self.assertEqual(cli_router.main([command, self.directory.name]), 0)
                route.assert_called_once_with([command, self.directory.name])

    def test_old_snapshot_cannot_replace_new_result(self):
        done = {'request_id': 'm', 'status': 'complete', 'text': 'done', 'observed_at_ns': 20, 'observed_boot_id': 'boot-one'}
        live.remember(self.directory, done)
        live.remember(self.directory, {'request_id': 'm', 'status': 'running', 'text': '', 'observed_at_ns': 10, 'observed_boot_id': 'boot-one'})
        self.assertEqual(live.read(self.directory)['current_result'], done)
        self.assertEqual((self.turn / 'result.txt').read_text(), 'done')

    def test_wait_returns_newer_retained_result_for_same_cursor(self):
        live.update(self.directory, pricing_warning='fixture warning')
        stale = {'request_id': 'm', 'status': 'needs_input', 'questions': ['answered'],
                 'observed_at_ns': 10, 'observed_boot_id': 'boot-one'}
        done = {'request_id': 'm', 'status': 'complete', 'text': 'done',
                'observed_at_ns': 20, 'observed_boot_id': 'boot-one'}
        live.remember(self.directory, done)
        live.remember(self.directory, stale)
        result = live.wait_result(self.directory, stale, 'm')
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['text'], 'done')
        self.assertNotIn('questions', result)
        self.assertEqual(result['run_id'], self.directory.name)
        self.assertEqual(result['pricing_warning'], 'fixture warning')
        live.update(self.directory, current_request_id='next')
        self.assertEqual(live.wait_result(self.directory, stale, 'm')['status'], 'superseded')

    def test_newer_provisional_idle_does_not_replace_timeout_interruption_in_status_or_wait(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'observation_started_at_ns': 20, 'observed_at_ns': 30, 'observed_boot_id': 'boot',
                       'text': 'partial output', 'error': {'name': 'MessageAbortedError'}}
        provisional = {'session_id': 's', 'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                       'observation_started_at_ns': 10, 'observed_at_ns': 40, 'observed_boot_id': 'boot',
                       'incomplete_reason': 'dispatched_without_execution', 'text': ''}
        live.update(self.directory, request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
        live.remember(self.directory, interrupted)
        expected = {**interrupted, **worker.timeout_diagnostic(2)}
        api = mock.Mock()
        api.snapshot.return_value = provisional
        with (mock.patch.object(live, 'client', return_value=api), mock.patch.object(worker, 'STATE', self.root),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(live.status(self.directory)['reason'], 'timeout')
            self.assertEqual(live.wait_result(self.directory, provisional, 'm')['status'], 'interrupted')
            self.assertEqual(live.main(['wait', self.directory.name]), 124)
        result = json.loads(output.getvalue())
        self.assertEqual(result['text'], interrupted['text'])
        self.assertEqual(result['error'], interrupted['error'])
        self.assertEqual(result['reason'], 'timeout')
        self.assertEqual(live.read(self.directory)['current_result'], expected)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])
        for field in ('session_id', 'request_id', 'observed_boot_id'):
            self.assertFalse(live.remember(self.directory, {**provisional, field: 'other'}))
        complete = {**interrupted, 'status': 'complete', 'text': 'definitive result', 'observed_at_ns': 50}
        self.assertTrue(live.remember(self.directory, complete))
        self.assertEqual(live.wait_result(self.directory, provisional, 'm')['text'], complete['text'])

    def test_wait_releases_control_while_owner_settles_receipt_or_cursor_advances(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'native_status': 'idle', 'text': 'native partial', 'error': 'native interruption'}
        claim = live.TimeoutReceiptRetry(self.directory)
        claim.prepare()
        for outcome in ('timeout', 'superseded', 'owner exit', 'grace expires'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_request_id='m', request_cancellation=None, current_result=None)
                elapsed = 0

                def owner_step(seconds):
                    nonlocal elapsed
                    elapsed += seconds
                    if outcome == 'grace expires':
                        return
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        if outcome == 'timeout':
                            live.update(self.directory, request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
                            live.remember(self.directory, interrupted, report_projection_failure=True)
                        claim.close()
                        if outcome == 'superseded':
                            live.update(self.directory, current_request_id='next', latest_turn='turn-next')

                with claim.attempt(), mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed), \
                        mock.patch.object(live.time, 'sleep', side_effect=owner_step) as sleep:
                    result = live.wait_result(self.directory, interrupted, 'm')
                sleep.assert_called()
                if outcome == 'superseded':
                    self.assertEqual(result['status'], 'superseded')
                    self.assertEqual(result['next_request_id'], 'next')
                else:
                    self.assertEqual(result['status'], 'interrupted')
                    self.assertEqual(result['text'], 'native partial')
                    self.assertEqual(result['error'], 'native interruption')
                    if outcome == 'timeout':
                        self.assertEqual(result['reason'], 'timeout')
                        self.assertNotIn('timeout_attribution_unresolved', result)
                    else:
                        self.assertNotIn('reason', result)
                        self.assertTrue(result['timeout_attribution_unresolved'])
                if outcome == 'grace expires':
                    self.assertEqual(elapsed, live.WAIT_TIMEOUT_RECEIPT_SECONDS)
                live.update(self.directory, latest_turn=self.turn.name)

        with mock.patch.object(live.time, 'sleep') as sleep:
            self.assertEqual(live.wait_result(self.directory, interrupted, 'm')['status'], 'interrupted')
        sleep.assert_not_called()
        live.update(self.directory, request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
        with claim.attempt(), mock.patch.object(live.time, 'sleep') as sleep:
            self.assertEqual(live.wait_result(self.directory, interrupted, 'm')['reason'], 'timeout')
        sleep.assert_not_called()

    def test_wait_uses_newer_definitive_result_while_timeout_receipt_is_occupied(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'observed_at_ns': 10, 'observed_boot_id': 'boot', 'text': 'partial'}
        complete = {**interrupted, 'status': 'complete', 'observed_at_ns': 20, 'text': 'final'}
        claim = live.TimeoutReceiptRetry(self.directory)
        claim.prepare()
        for retained in (
                complete, {**complete, 'observed_boot_id': 'other'}, {**complete, 'session_id': 'other'},
                {**complete, 'request_id': 'other'}, {**complete, 'observed_at_ns': 5},
                {**complete, 'status': 'incomplete', 'incomplete_reason': 'dispatched_without_execution'}):
            with self.subTest(retained=retained):
                live.update(self.directory, current_result=interrupted)

                def owner_step(seconds):
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        live.update(self.directory, current_result=retained)
                        if retained != complete:
                            claim.close()

                with (claim.attempt(), mock.patch.object(live, 'status', return_value=interrupted),
                      mock.patch.object(worker, 'STATE', self.root),
                      mock.patch.object(live.time, 'sleep', side_effect=owner_step) as sleep,
                      contextlib.redirect_stdout(io.StringIO()) as output):
                    self.assertEqual(live.main(['wait', self.directory.name]), 0 if retained == complete else 124)
                sleep.assert_called_once()
                result = json.loads(output.getvalue())
                self.assertEqual(result['text'], 'final' if retained == complete else 'partial')
                self.assertEqual(bool(result.get('timeout_attribution_unresolved')), retained != complete)

    def test_wait_continues_for_newer_interruption_with_one_receipt_grace_budget(self):
        previous = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted', 'observed_boot_id': 'boot',
                    'observed_at_ns': 10, 'text': 'initial partial'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        for outcome in ('settled', 'complete', 'deadline'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_result=previous, request_cancellation=None)
                claim = live.TimeoutReceiptRetry(self.directory)
                elapsed = 0
                polls = 0

                def owner_step(seconds):
                    nonlocal elapsed, polls
                    elapsed += seconds
                    polls += 1
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        latest = {**previous, 'observed_at_ns': 10 + polls, 'text': f'partial {polls}'}
                        if polls == 2 and outcome == 'settled':
                            live.update(self.directory, current_result=latest, request_cancellation=timeout)
                            claim.close()
                        elif polls == 2 and outcome == 'complete':
                            live.update(self.directory, current_result={**latest, 'status': 'complete', 'text': 'final'})
                        else:
                            live.update(self.directory, current_result=latest)

                with (claim.attempt(), mock.patch.object(live, 'WAIT_TIMEOUT_RECEIPT_SECONDS', 0.15),
                      mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                      mock.patch.object(live.time, 'sleep', side_effect=owner_step)):
                    result = live.wait_result(self.directory, previous, 'm')
                self.assertEqual(polls, 3 if outcome == 'deadline' else 2)
                self.assertLessEqual(elapsed, 0.15)
                if outcome == 'settled':
                    self.assertEqual(result['status'], 'interrupted')
                    self.assertEqual(result['text'], 'partial 2')
                    self.assertEqual(result['reason'], 'timeout')
                elif outcome == 'complete':
                    self.assertEqual(result['status'], 'complete')
                    self.assertEqual(result['text'], 'final')
                else:
                    self.assertEqual(result['status'], 'interrupted')
                    self.assertEqual(result['text'], 'partial 3')
                    self.assertTrue(result['timeout_attribution_unresolved'])

    def test_wait_tracks_durable_pending_timeout_without_an_owner_claim(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        active = {'request_id': 'm', 'session_id': 's', 'status': 'interrupted', 'native_status': 'busy',
                  'observed_boot_id': 'boot', 'observed_at_ns': 10, 'text': 'active assistant output'}
        idle = {**active, 'native_status': 'idle', 'observed_at_ns': 20, 'text': 'final partial'}
        for outcome in ('settle', 'active failure', 'clear', 'manual', 'complete', 'budget'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_result=active, pending_timeout_cancellation=pending,
                            request_cancellation=None, manual_abort_uncertain=None)
                elapsed = 0
                polls = 0

                def update(seconds):
                    nonlocal elapsed, polls
                    polls += 1
                    elapsed += seconds
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        if outcome == 'active failure' and polls == 1:
                            live.remember(self.directory, {**active, 'status': 'failed', 'observed_at_ns': 15})
                        elif outcome in ('settle', 'active failure'):
                            live.remember(self.directory, idle)
                        elif outcome == 'clear':
                            live.update(self.directory, pending_timeout_cancellation=None)
                        elif outcome == 'manual':
                            live.update(self.directory, manual_abort_uncertain='m')
                        elif outcome == 'complete':
                            live.remember(self.directory, {**idle, 'status': 'complete'})

                self.assertFalse(live.timeout_receipt_occupied(self.directory))
                with (mock.patch.object(live, 'WAIT_TIMEOUT_RECEIPT_SECONDS', 0.15),
                      mock.patch.object(live.time, 'monotonic', side_effect=lambda: elapsed),
                      mock.patch.object(live.time, 'sleep', side_effect=update)):
                    result = live.wait_result(self.directory, active, 'm')
                self.assertEqual(polls, {'budget': 3, 'manual': 3, 'active failure': 2}.get(outcome, 1))
                self.assertLessEqual(elapsed, 0.15)
                self.assertEqual(result['status'], 'complete' if outcome == 'complete' else 'interrupted')
                self.assertEqual(result.get('reason'), 'timeout' if outcome in ('settle', 'active failure') else None)
                self.assertEqual(bool(result.get('timeout_attribution_unresolved')), outcome in ('budget', 'manual'))
                if outcome in ('settle', 'active failure'):
                    self.assertEqual(result['text'], 'final partial')

    def test_wait_uses_receipt_grace_when_active_failure_lands_before_control_lock(self):
        interrupted = {'request_id': 'm', 'session_id': 's', 'status': 'interrupted',
                       'native_status': 'busy', 'observed_boot_id': 'boot',
                       'observed_at_ns': 10, 'text': 'partial'}
        failed = {**interrupted, 'status': 'failed', 'observed_at_ns': 15}
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, current_result=failed, request_cancellation=None,
                    pending_timeout_cancellation=pending)

        def settle(seconds):
            with live.locked(self.directory / 'control.lock', blocking=False):
                live.remember(self.directory, {**interrupted, 'native_status': 'idle',
                                               'observed_at_ns': 20, 'text': 'settled partial'})

        with mock.patch.object(live.time, 'sleep', side_effect=settle) as sleep:
            result = live.wait_result(self.directory, interrupted, 'm')
        sleep.assert_called_once()
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(result['reason'], 'timeout')
        self.assertEqual(result['text'], 'settled partial')

        # A new active failure without a pending receipt still follows the
        # ordinary retained-result ordering. A settled failure also wins.
        for retained, receipt in ((failed, None), ({**failed, 'native_status': 'idle'}, pending)):
            with self.subTest(retained=retained, receipt=receipt):
                live.update(self.directory, current_result=retained, request_cancellation=None,
                            pending_timeout_cancellation=receipt)
                with mock.patch.object(live.time, 'sleep') as sleep:
                    self.assertEqual(live.wait_result(self.directory, interrupted, 'm')['status'], 'failed')
                sleep.assert_not_called()

    def test_wait_keeps_exact_interruption_over_newer_provisional_and_allows_receipt_grace(self):
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'observed_at_ns': 20, 'observed_boot_id': 'boot', 'text': 'partial'}
        provisional = {**interrupted, 'status': 'incomplete', 'incomplete_reason': 'dispatched_without_execution',
                       'observed_at_ns': 30, 'text': ''}
        live.update(self.directory, current_result=provisional)
        claim = live.TimeoutReceiptRetry(self.directory)
        timeout = {'request_id': 'm', 'timeout_seconds': 2}

        def owner_step(seconds):
            with live.locked(self.directory / 'control.lock', blocking=False):
                live.update(self.directory, request_cancellation=timeout)
                claim.close()

        with claim.attempt(), mock.patch.object(live.time, 'sleep', side_effect=owner_step) as sleep:
            result = live.wait_result(self.directory, interrupted, 'm')
        sleep.assert_called_once()
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(result['text'], 'partial')
        self.assertEqual(result['reason'], 'timeout')

    def test_controls_do_not_stop_queued_idle_request(self):
        from argparse import Namespace
        api = mock.Mock()
        api.snapshot.return_value = {'request_id': 'm', 'status': 'queued',
                                     'native_status': 'idle', 'questions': []}
        with mock.patch.object(live, 'client', return_value=api), mock.patch.object(live, 'signal_owned') as stop:
            with self.assertRaisesRegex(ValueError, 'idle worker'):
                live.configure_idle(self.directory, Namespace(max_steps=3))
        stop.assert_not_called()
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')

    def test_new_boot_observation_replaces_old_monotonic_time(self):
        live.remember(self.directory, {'request_id': 'm', 'status': 'running', 'text': 'old',
            'observed_at_ns': 9999, 'observed_boot_id': 'previous-boot'})
        live.remember(self.directory, {'request_id': 'm', 'status': 'complete', 'text': 'new',
            'observed_at_ns': 1, 'observed_boot_id': 'current-boot'})
        self.assertEqual((self.turn / 'result.txt').read_text(), 'new')

    def test_status_does_not_relabel_stale_snapshot_as_pending_request(self):
        api = mock.Mock()
        def snapshot(*args):
            live.update(self.directory, current_request_id='new', current_result=None, pending_dispatch='turn-new')
            return {'request_id': 'm', 'status': 'running', 'text': 'old output', 'execution_observed': True}
        api.snapshot.side_effect = snapshot
        with mock.patch.object(live, 'client', return_value=api):
            result = live.status(self.directory)
        self.assertEqual(result['request_id'], 'new')
        self.assertEqual(result['text'], '')
        self.assertNotIn('execution_observed', result)
        self.assertEqual(result['failure_reason'], 'dispatch_unconfirmed')

    def test_submission_lock_covers_controls_and_admission(self):
        acquired = []
        @contextlib.contextmanager
        def lock(path, **kwargs):
            acquired.append(path.name)
            try: yield
            finally: acquired.pop()
        def controls(*args):
            self.assertEqual(acquired, ['submission.lock'])
        def admission(*args):
            self.assertEqual(acquired, ['submission.lock'])
            return 'accepted'
        with mock.patch.object(live, 'locked', side_effect=lock), mock.patch.object(live, 'configure_idle', side_effect=controls), mock.patch.object(live, '_send', side_effect=admission):
            self.assertEqual(live.send(self.directory, 'task', 'key', controls=object()), 'accepted')
            self.assertEqual(live.send(self.directory, 'task', 'key'), 'accepted')

    def test_duplicate_with_controls_returns_receipt_without_changing_backend(self):
        import hashlib
        live.atomic(self.turn / 'receipt.json', {'submission_id': 'same',
            'task_sha256': hashlib.sha256(b'task').hexdigest(), 'request_id': 'm',
            'stage_status': 'staged', 'dispatch_status': 'confirmed'})
        with mock.patch.object(live, 'configure_idle') as configure, mock.patch.object(live, '_send') as send:
            result = live.send(self.directory, 'task', 'same', controls=object())
        self.assertTrue(result['already_submitted'])
        configure.assert_not_called()
        send.assert_not_called()

    def test_uncertain_duplicate_with_controls_does_not_change_backend(self):
        import hashlib
        live.atomic(self.turn / 'receipt.json', {'submission_id': 'same',
            'task_sha256': hashlib.sha256(b'task').hexdigest(), 'stage_status': 'pending'})
        with mock.patch.object(live, 'configure_idle') as configure:
            with self.assertRaisesRegex(ValueError, 'uncertain native staging'):
                live.send(self.directory, 'task', 'same', controls=object())
        configure.assert_not_called()

    def test_stopped_without_cached_result_keeps_failure_identity(self):
        live.update(self.directory, server_lifecycle='stopped', current_result=None)
        result = live.status(self.directory)
        self.assertEqual(result['request_id'], 'm')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failure_reason'], 'backend_stopped_without_terminal_receipt')

    def test_recovery_snapshot_reaps_only_confirmed_terminal_idle(self):
        live.update(self.directory, idle_reap_seconds=1)
        api, stopping = mock.Mock(), threading.Event()
        result = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle', 'text': 'done'}
        api.snapshot.return_value = result
        with mock.patch.object(live.time, 'monotonic', return_value=10):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), result, None, stopping)
        self.assertEqual(since, ('m', 10))
        self.assertFalse(stopping.is_set())
        with mock.patch.object(live.time, 'monotonic', return_value=12):
            live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), result, since, stopping)
        self.assertTrue(stopping.is_set())
        self.assertTrue(live.read(self.directory)['stop_requested'])

    def test_protected_activity_restarts_idle_interval_for_same_request(self):
        live.update(self.directory, idle_reap_seconds=30)
        api, stopping = mock.Mock(), threading.Event()
        idle = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle'}
        busy = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        api.snapshot.return_value = busy
        with mock.patch.object(live.time, 'monotonic', return_value=10):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), idle, None, stopping)
        with mock.patch.object(live.time, 'monotonic', return_value=40):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), idle, since, stopping)
        self.assertIsNone(since)
        self.assertFalse(stopping.is_set())
        api.snapshot.return_value = idle
        with mock.patch.object(live.time, 'monotonic', return_value=41):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), idle, since, stopping)
        self.assertEqual(since, ('m', 41))
        self.assertFalse(stopping.is_set())
        with mock.patch.object(live.time, 'monotonic', return_value=70):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), idle, since, stopping)
        self.assertFalse(stopping.is_set())
        with mock.patch.object(live.time, 'monotonic', return_value=71):
            live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), idle, since, stopping)
        self.assertTrue(stopping.is_set())

    def test_reaper_retains_final_protected_snapshot_before_stop(self):
        live.update(self.directory, idle_reap_seconds=1)
        provisional = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                       'incomplete_reason': 'idle_unfinished_assistant', 'text': 'partial'}
        final = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle', 'text': 'final answer'}
        api, stopping = mock.Mock(), threading.Event()
        api.snapshot.return_value = final
        with mock.patch.object(live.time, 'monotonic', return_value=12):
            live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), provisional, ('m', 10), stopping)
        self.assertTrue(stopping.is_set())
        self.assertEqual(live.read(self.directory)['current_result'], final)
        self.assertEqual((self.turn / 'result.txt').read_text(), 'final answer')
        live.update(self.directory, server_lifecycle='stopped')
        self.assertEqual(live.status(self.directory)['text'], 'final answer')
        self.assertEqual(live.wait(self.directory)['text'], 'final answer')

    def test_reaper_rechecks_when_final_interruption_does_not_supersede_retained_activity(self):
        live.update(self.directory, idle_reap_seconds=1)
        api, stopping = mock.Mock(), threading.Event()
        provisional_idle = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                            'incomplete_reason': 'idle_unfinished_assistant'}
        stamp = {'request_id': 'm', 'session_id': 's', 'observed_boot_id': 'boot'}
        running = {**stamp, 'status': 'running', 'native_status': 'busy',
                   'observation_started_at_ns': 12, 'observed_at_ns': 24}
        interruption = {**stamp, 'status': 'interrupted', 'native_status': 'idle',
                        'observation_started_at_ns': 10, 'observed_at_ns': 20}

        def overlapping_idle(*args):
            live.remember(self.directory, running)
            return interruption

        api.snapshot.side_effect = overlapping_idle
        with mock.patch.object(live.time, 'monotonic', return_value=12):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory),
                                                  provisional_idle, ('m', 10), stopping)
        self.assertIsNone(since)
        self.assertFalse(stopping.is_set())
        self.assertFalse(live.read(self.directory).get('stop_requested'))
        self.assertEqual(live.read(self.directory)['current_result'], running)

        later = {**interruption, 'observation_started_at_ns': 25, 'observed_at_ns': 30}
        api.snapshot.side_effect = None
        api.snapshot.return_value = later
        with mock.patch.object(live.time, 'monotonic', return_value=13):
            since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory),
                                                  later, since, stopping)
        with mock.patch.object(live.time, 'monotonic', return_value=14):
            live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory),
                                          later, since, stopping)
        self.assertTrue(stopping.is_set())
        self.assertEqual(live.read(self.directory)['current_result'], later)

    def test_reaper_can_stop_with_an_already_retained_interruption(self):
        retained = {'request_id': 'm', 'session_id': 's', 'status': 'interrupted',
                    'native_status': 'idle', 'text': 'retained partial output'}
        live.remember(self.directory, retained)
        live.update(self.directory, idle_reap_seconds=1)
        provisional = {'request_id': 'm', 'session_id': 's', 'status': 'incomplete',
                       'native_status': 'idle', 'incomplete_reason': 'idle_unfinished_assistant'}
        api, stopping = mock.Mock(), threading.Event()
        api.snapshot.return_value = provisional
        with mock.patch.object(live.time, 'monotonic', return_value=12):
            live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory),
                                          provisional, ('m', 10), stopping)
        self.assertTrue(stopping.is_set())
        self.assertTrue(live.read(self.directory)['stop_requested'])
        self.assertEqual(live.read(self.directory)['current_result'], retained)

    def test_controls_validate_before_stopping_idle_backend(self):
        from argparse import Namespace
        args = Namespace(timeout=-1, max_steps=None, max_output_tokens=None,
                         context_window=None, model_output_limit=None, long_context=None)
        with mock.patch.object(live, 'client') as client, mock.patch.object(live, 'signal_owned') as stop:
            with self.assertRaisesRegex(ValueError, 'Timeout must be positive'):
                live.configure_idle(self.directory, args)
        client.assert_not_called()
        stop.assert_not_called()

    def test_controls_retain_terminal_snapshot_before_stopping_backend(self):
        from argparse import Namespace
        args = Namespace(timeout=0, max_steps=None, max_output_tokens=None,
                         context_window=None, model_output_limit=None, long_context=None)
        final = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle',
                 'questions': [], 'text': 'final control answer'}
        api = mock.Mock()
        api.snapshot.return_value = final
        def stop(*args):
            self.assertEqual(live.read(self.directory)['current_result'], final)
            self.assertEqual((self.turn / 'result.txt').read_text(), 'final control answer')
            raise OSError('fixture stops after retained proof')
        with mock.patch.object(live, 'client', return_value=api), mock.patch.object(live, 'signal_owned', side_effect=stop):
            with self.assertRaisesRegex(OSError, 'retained proof'):
                live.configure_idle(self.directory, args)

    def test_controls_leave_backend_and_settings_unchanged_with_unresolved_timeout(self):
        from argparse import Namespace
        args = Namespace(timeout=0)
        provisional = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                       'questions': [], 'incomplete_reason': 'dispatched_without_execution'}
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        settings = self.directory / 'settings.json'
        settings.write_text('original settings')
        api = mock.Mock()
        api.snapshot.return_value = provisional
        for lifecycle in ('running', 'stopped'):
            with self.subTest(lifecycle=lifecycle):
                live.update(self.directory, timeout_seconds=2, pending_timeout_cancellation=pending,
                            server_lifecycle=lifecycle)
                with (mock.patch.object(live, 'client', return_value=api) as client,
                      mock.patch.object(live, 'signal_owned') as stop,
                      self.assertRaisesRegex(ValueError, 'unresolved timeout attribution; controls were not changed')):
                    live.configure_idle(self.directory, args)
                stop.assert_not_called()
                self.assertEqual(client.call_count, int(lifecycle == 'running'))
                meta = live.read(self.directory)
                self.assertEqual(meta['timeout_seconds'], 2)
                self.assertEqual(meta['pending_timeout_cancellation'], pending)
                self.assertNotIn('controls_pending', meta)
                self.assertEqual(settings.read_text(), 'original settings')

    def test_controls_identify_stopped_worker_recovery_for_competing_aborts(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, pending_timeout_cancellation=pending, manual_abort_uncertain='m')
        with self.assertRaisesRegex(ValueError, 'run cancel on the stopped worker.*live cancel does not clear'):
            live.require_control_result(self.directory, live.read(self.directory))
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)

    def test_controls_require_durable_timeout_projection_before_signal_or_settings(self):
        from argparse import Namespace
        args = Namespace(timeout=0, long_context=None, context_window=None, model_output_limit=None)
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'questions': [], 'text': 'retained text'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        expected = {**interrupted, **worker.timeout_diagnostic(2)}
        status_file = self.turn / 'status.json'
        settings = self.directory / 'settings.json'
        original_settings = '{"agent":{"worker":{"prompt":"original"}}}'
        api = mock.Mock()
        api.snapshot.return_value = {**interrupted, 'status': 'incomplete', 'text': '',
                                     'incomplete_reason': 'dispatched_without_execution'}
        atomic = live.atomic

        def refuse_status_projection(path, value):
            if path == status_file:
                raise OSError('status replace unavailable')
            atomic(path, value)

        def signal_after_receipt(*args):
            self.assertEqual(json.loads(status_file.read_text()), expected)
            self.publish_stopped_while_signalling()
            return True

        for lifecycle in ('running', 'stopped'):
            with self.subTest(lifecycle=lifecycle):
                settings.write_text(original_settings)
                live.update(self.directory, allow_write=False, request_cancellation=timeout,
                            timeout_seconds=2, server_lifecycle=lifecycle, current_result=None)
                live.remember(self.directory, interrupted)
                live.atomic(status_file, interrupted)
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned', side_effect=signal_after_receipt) as signal,
                      mock.patch.object(worker, 'config', return_value={'agent': {'worker': {}}}) as config,
                      mock.patch.object(live, 'live_settings', side_effect=lambda config, **kwargs: config)):
                    with (mock.patch.object(live, 'atomic', side_effect=refuse_status_projection),
                          self.assertRaisesRegex(ValueError, 'controls were not changed.*status replace unavailable')):
                        live.configure_idle(self.directory, args)
                    signal.assert_not_called()
                    config.assert_not_called()
                    live.atomic(status_file, expected)
                    with (mock.patch.object(worker, 'sync_directory', side_effect=OSError('turn sync failed')) as sync,
                          self.assertRaisesRegex(ValueError, 'controls were not changed.*turn sync failed')):
                        live.configure_idle(self.directory, args)
                    sync.assert_called_once_with(self.turn)
                    signal.assert_not_called()
                    config.assert_not_called()
                    self.assertEqual(settings.read_text(), original_settings)
                    self.assertEqual(live.read(self.directory)['timeout_seconds'], 2)
                    self.assertFalse(live.read(self.directory).get('controls_pending'))
                    live.configure_idle(self.directory, args)
                    self.assertEqual(signal.call_count, int(lifecycle == 'running'))
                    config.assert_called_once()
                    self.assertIsNone(live.read(self.directory)['timeout_seconds'])

    def test_controls_refuse_to_stop_or_change_settings_if_manual_partial_cannot_be_projected(self):
        from argparse import Namespace
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'questions': [], 'text': 'manual partial'}
        api = mock.Mock()
        api.snapshot.return_value = {**interrupted, 'status': 'incomplete',
                                     'incomplete_reason': 'dispatched_without_execution'}
        settings_file = self.directory / 'settings.json'
        settings_file.write_text('original settings')
        for lifecycle in ('running', 'stopped'):
            with self.subTest(lifecycle=lifecycle):
                live.update(self.directory, current_result=interrupted, server_lifecycle=lifecycle,
                            request_cancellation={'request_id': 'm', 'timeout_seconds': None})
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned') as signal,
                      mock.patch.object(worker, 'config') as config,
                      mock.patch.object(worker, 'durable_text', side_effect=OSError('text projection failed')),
                      self.assertRaisesRegex(ValueError, 'controls were not changed.*text projection failed')):
                    live.configure_idle(self.directory, Namespace(timeout=0))
                signal.assert_not_called()
                config.assert_not_called()
                self.assertEqual(settings_file.read_text(), 'original settings')
                self.assertEqual(live.read(self.directory)['server_lifecycle'], lifecycle)
                self.assertNotIn('controls_pending', live.read(self.directory))

    def test_idle_timer_restarts_for_new_request_without_observed_activity(self):
        live.update(self.directory, idle_reap_seconds=30)
        api, stopping = mock.Mock(), threading.Event()
        result = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle'}
        api.snapshot.return_value = result
        with mock.patch.object(live.time, 'monotonic', return_value=39):
            since = live.reconcile_owner_snapshot(self.directory, api, 's',
                live.read(self.directory), result, ('previous', 10), stopping)
        self.assertEqual(since, ('m', 39))
        self.assertFalse(stopping.is_set())
        with mock.patch.object(live.time, 'monotonic', return_value=40):
            since = live.reconcile_owner_snapshot(self.directory, api, 's',
                live.read(self.directory), result, since, stopping)
        self.assertEqual(since, ('m', 39))
        self.assertFalse(stopping.is_set())
        api.snapshot.assert_not_called()
        with mock.patch.object(live.time, 'monotonic', return_value=69):
            live.reconcile_owner_snapshot(self.directory, api, 's',
                live.read(self.directory), result, since, stopping)
        self.assertTrue(stopping.is_set())

    def test_idle_unanswered_continuation_can_resume_or_ask_question(self):
        for result in [
                {'status': 'running', 'native_status': 'busy'},
                {'status': 'needs_input', 'questions': [{'id': 'q'}]}]:
            with self.subTest(result=result):
                prior = {'request_id': 'm', 'status': 'incomplete',
                         'incomplete_reason': 'idle_unanswered_continuation'}
                live.update(self.directory, current_result=prior)
                expected = {'request_id': 'm', **result}
                live.remember(self.directory, expected)
                self.assertEqual(live.read(self.directory)['current_result'], expected)

    def test_recovery_snapshot_does_not_reap_active_work(self):
        live.update(self.directory, idle_reap_seconds=1)
        api, stopping = mock.Mock(), threading.Event()
        result = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        since = live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), result, ('m', 1), stopping)
        self.assertIsNone(since)
        self.assertFalse(stopping.is_set())
        api.snapshot.assert_not_called()

    def test_old_wait_cursor_is_superseded_before_observation(self):
        with mock.patch.object(live, 'status') as status:
            result = live.wait(self.directory, 'older')
        self.assertEqual(result['status'], 'superseded')
        status.assert_not_called()

    def test_timeout_is_enforced_without_events(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        api.abort.return_value = True
        live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_called_once_with('s')
        meta = live.read(self.directory)
        self.assertIsNone(meta.get('request_cancellation'))
        self.assertEqual(meta['pending_timeout_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})

    def test_busy_timeout_ack_requires_exact_interruption_before_attribution(self):
        busy = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        interrupted = {**busy, 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial'}
        complete = {**interrupted, 'status': 'complete'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        for observed in (busy, interrupted, complete, {**interrupted, 'session_id': 'other'},
                         TimeoutError('confirmation unavailable')):
            with self.subTest(observed=observed):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [busy, observed]
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')
                meta = live.read(self.directory)
                self.assertEqual(meta['request_cancellation'], timeout if observed == interrupted else None)
                self.assertEqual(meta['pending_timeout_cancellation'],
                                 timeout if observed == busy or isinstance(observed, TimeoutError) else None)
                api.abort.assert_called_once_with('s')
                self.assertEqual(api.cancellation_snapshot.call_args_list, [mock.call('s', 'm')] * 2)

    def test_ack_of_running_request_preserves_busy_interruption_as_pending_until_idle(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        running = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                   'observed_boot_id': 'boot', 'observed_at_ns': 10, 'execution_observed': True}
        for native_status in ('busy', 'retry'):
            for ending in ('interrupted', 'complete'):
                with self.subTest(native_status=native_status, ending=ending):
                    active = {**running, 'status': 'interrupted', 'native_status': native_status,
                              'observed_at_ns': 20, 'text': 'native error while still working'}
                    live.update(self.directory, current_result=None, request_cancellation=None,
                                pending_timeout_cancellation=None, submitted_at=time.time() - 5, timeout_seconds=2)
                    api = mock.Mock()
                    api.abort.return_value = True
                    api.cancellation_snapshot.side_effect = [running, active]
                    live.enforce_timeout(self.directory, api, 's')
                    meta = live.read(self.directory)
                    self.assertEqual(meta['pending_timeout_cancellation'], pending)
                    self.assertIsNone(meta['request_cancellation'])
                    self.assertEqual(meta['current_result'], active)
                    live.remember(self.directory, {**active, 'status': ending, 'native_status': 'idle', 'observed_at_ns': 30})
                    final = live.read(self.directory)
                    self.assertIsNone(final['pending_timeout_cancellation'])
                    self.assertEqual(final['request_cancellation'], pending if ending == 'interrupted' else None)
                    self.assertEqual(final['current_result'].get('reason'), 'timeout' if ending == 'interrupted' else None)
                    api.abort.assert_called_once_with('s')

    def test_newer_running_confirmation_keeps_deadline_ack_pending(self):
        running = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                   'observed_boot_id': 'boot', 'observed_at_ns': 10}
        idle = {**running, 'status': 'interrupted', 'native_status': 'idle', 'observed_at_ns': 15}
        newer_running = {**running, 'observed_at_ns': 20}
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        for ending in ('complete', 'interrupted'):
            with self.subTest(ending=ending):
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            current_result=None, request_cancellation=None, pending_timeout_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [running, newer_running]

                def abort(session):
                    live.remember(self.directory, idle)
                    return True

                api.abort.side_effect = abort
                live.enforce_timeout(self.directory, api, 's')
                live.remember(self.directory, idle)  # Re-reading the earlier idle evidence cannot settle it.
                meta = live.read(self.directory)
                self.assertEqual(meta['current_result'], newer_running)
                self.assertEqual(meta['pending_timeout_cancellation'], pending)
                self.assertIsNone(meta['request_cancellation'])
                live.remember(self.directory, {**idle, 'status': ending, 'observed_at_ns': 30})
                meta = live.read(self.directory)
                self.assertIsNone(meta['pending_timeout_cancellation'])
                self.assertEqual(meta['request_cancellation'], pending if ending == 'interrupted' else None)

    def test_retry_of_busy_interruption_ack_cannot_settle_against_older_idle_result(self):
        running = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                   'observed_boot_id': 'boot', 'observed_at_ns': 10}
        older_idle = {**running, 'status': 'interrupted', 'native_status': 'idle', 'observed_at_ns': 15}
        busy = {**older_idle, 'native_status': 'busy', 'observed_at_ns': 20}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        api = mock.Mock()
        rechecked_busy = {**busy, 'observed_at_ns': 25}
        api.cancellation_snapshot.side_effect = [running, busy, rechecked_busy]

        def abort(session):
            live.remember(self.directory, older_idle)
            return True

        api.abort.side_effect = abort
        with (mock.patch.object(live, 'commit_retained_timeout', side_effect=OSError('ACK write failed')),
              self.assertRaisesRegex(OSError, 'ACK write failed')):
            live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        self.assertIsNone(retry.evidence['result'])
        self.assertEqual(retry.evidence['active_interruption'], busy)
        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        meta = live.read(self.directory)
        self.assertEqual(meta['current_result'], rechecked_busy)
        self.assertIsNone(meta.get('request_cancellation'))
        self.assertEqual(meta['pending_timeout_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
        live.remember(self.directory, {**older_idle, 'observed_at_ns': 30})
        self.assertEqual(live.read(self.directory)['current_result']['reason'], 'timeout')
        self.assertEqual(api.abort.call_args_list, [mock.call('s'), mock.call('s')])

    def test_terminal_assistant_while_native_active_still_gets_unattributed_deadline_abort(self):
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        for status in ('failed', 'interrupted'):
            for native_status in ('busy', 'retry'):
                with self.subTest(status=status, native_status=native_status):
                    active = {'session_id': 's', 'request_id': 'm', 'status': status, 'native_status': native_status,
                              'text': 'assistant already stopped', 'observed_at_ns': 10, 'observed_boot_id': 'boot'}
                    idle = {**active, 'native_status': 'idle', 'observed_at_ns': 20}
                    live.update(self.directory, current_result=active, request_cancellation=None,
                                pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                    api = mock.Mock()
                    api.cancellation_snapshot.side_effect = [active, idle]
                    api.abort.return_value = True
                    live.enforce_timeout(self.directory, api, 's')
                    self.assertIsNone(live.read(self.directory).get('pending_timeout_cancellation'))
                    self.assertIsNone(live.read(self.directory).get('request_cancellation'))
                    api.abort.assert_called_once_with('s')
                    live.enforce_timeout(self.directory, api, 's')
                    self.assertEqual(live.read(self.directory)['current_result'], idle)
                    self.assertIsNone(live.read(self.directory).get('request_cancellation'))
                    api.abort.assert_called_once_with('s')

                    live.update(self.directory, pending_timeout_cancellation=timeout)
                    live.remember(self.directory, {**active, 'observed_at_ns': 30})
                    meta = live.read(self.directory)
                    self.assertEqual(meta['pending_timeout_cancellation'], timeout)
                    self.assertIsNone(meta.get('request_cancellation'))

    def test_busy_terminal_deadline_enforcement_survives_failed_retry_receipt_write(self):
        queued = {'session_id': 's', 'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interruption = {**queued, 'status': 'interrupted', 'text': 'prior qualified output'}
        assistant_stopped = {**interruption, 'native_status': 'retry', 'text': 'still active'}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.side_effect = [queued, interruption, assistant_stopped]
        atomic = live.atomic

        def fail_metadata(path, data):
            if path.name == 'metadata.json':
                raise OSError('receipt write failed')
            atomic(path, data)

        with mock.patch.object(live, 'atomic', side_effect=fail_metadata):
            for expected_posts in (1, 2):
                with self.assertRaisesRegex(OSError, 'receipt write failed'):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(api.abort.call_count, expected_posts)
                if expected_posts == 1:
                    self.assertEqual(retry.evidence['result'], interruption)
                else:
                    self.assertIsNone(retry.evidence['result'])
                    self.assertEqual(retry.evidence['active_interruption'], assistant_stopped)
                self.assertIsNone(live.read(self.directory).get('request_cancellation'))

    def test_timeout_attribution_retries_qualified_interruption_without_another_abort(self):
        active = {'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                  'observation_started_at_ns': 1, 'observed_at_ns': 2, 'observed_boot_id': 'boot'}
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'text': 'partial output', 'observation_started_at_ns': 3, 'observed_at_ns': 10, 'observed_boot_id': 'boot'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        atomic = live.atomic
        for source in ('abort_confirmation', 'concurrent_observer'):
            with self.subTest(source=source):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = ([queued, interrupted] if source == 'abort_confirmation'
                    else [active, TimeoutError('confirmation unavailable')])

                def abort(session):
                    if source == 'concurrent_observer':
                        self.assertTrue(live.remember(self.directory, interrupted))
                    return True

                def fail_attribution(path, value):
                    if path == self.directory / 'metadata.json' and value.get('request_cancellation') == timeout:
                        raise OSError('attribution write failed before replace')
                    return atomic(path, value)

                api.abort.side_effect = abort
                with (mock.patch.object(live, 'atomic', side_effect=fail_attribution),
                      self.assertRaisesRegex(OSError, 'before replace')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])

                later = {**interrupted, 'observed_at_ns': 20}
                live.reconcile_owner_snapshot(self.directory, api, 's', live.read(self.directory), later, None,
                                              threading.Event(), timeout_retry=retry)
                api.abort.assert_called_once_with('s')
                self.assertEqual(api.cancellation_snapshot.call_count, 2)
                self.assertIsNone(retry.evidence)
                meta = live.read(self.directory)
                self.assertEqual(meta['request_cancellation'], timeout)
                expected = {**later, **live.batch.timeout_diagnostic(2)}
                self.assertEqual(meta['current_result'], expected)
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)

    def test_snapshot_stamps_start_before_reads_and_observation_after_reads(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        operations = []

        def start(clock):
            self.assertEqual(clock, transport.time.CLOCK_MONOTONIC)
            operations.append('start')
            return 51

        def finish():
            operations.append('finish')
            return 52

        def messages(*args):
            operations.append('messages')
            return []

        with (mock.patch.object(transport.time, 'clock_gettime_ns', side_effect=start),
              mock.patch.object(transport.time, 'monotonic_ns', side_effect=finish),
              mock.patch.object(api, 'messages_since', side_effect=messages),
              mock.patch.object(api, 'questions', return_value=[]),
              mock.patch.object(api, 'request', return_value={'s': {'type': 'busy'}})):
            result = api.snapshot('s', 'm')
        self.assertEqual(operations, ['start', 'messages', 'finish'])
        self.assertEqual(result['observation_started_at_ns'], 51)
        self.assertEqual(result['observed_at_ns'], 52)

    def test_snapshot_positively_identifies_latest_staged_user_request(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        staged = {'info': {'id': 'm1', 'role': 'user'}, 'parts': []}
        next_request = {'info': {'id': 'm2', 'role': 'user'}, 'parts': []}
        for messages, exact in (([], False), ([staged], True), ([next_request, staged], False)):
            with (self.subTest(messages=messages),
                  mock.patch.object(api, 'messages_since', return_value=messages),
                  mock.patch.object(api, 'questions', return_value=[]),
                  mock.patch.object(api, 'request', return_value={})):
                result = api.snapshot('s', 'm1')
                self.assertEqual(result.get('current_user_request_observed', False), exact)
                self.assertEqual(result['status'], 'queued')
                self.assertFalse(result['execution_observed'])

    def test_only_qualified_retry_can_prefer_interruption_to_overlapping_idle_read(self):
        idle = {'session_id': 's', 'request_id': 'm', 'status': 'queued', 'native_status': 'idle',
                'observed_boot_id': 'boot', 'observation_started_at_ns': 10, 'observed_at_ns': 40}
        interruption = {**idle, 'status': 'interrupted', 'text': 'partial',
                        'observation_started_at_ns': 20, 'observed_at_ns': 30}
        evidence = {'session_id': 's', 'request_id': 'm', 'turn': self.turn.name,
                    'timeout_seconds': 2, 'result': interruption}
        active = {**idle, 'status': 'running', 'native_status': 'busy'}
        legacy = {key: value for key, value in idle.items() if key != 'observation_started_at_ns'}
        for prior in (idle, active, legacy):
            with self.subTest(prior=prior):
                live.update(self.directory, current_result=prior, request_cancellation=None)
                self.assertFalse(live.remember(self.directory, interruption))
                self.assertEqual(live.read(self.directory)['current_result'], prior)
                accepted = live.remember(self.directory, interruption, timeout_retry=evidence)
                self.assertEqual(accepted, prior == idle)
                expected = {**interruption, **live.batch.timeout_diagnostic(2)} if prior == idle else prior
                self.assertEqual(live.read(self.directory)['current_result'], expected)
        for field in ('observed_boot_id', 'session_id', 'request_id'):
            self.assertFalse(live.idle_observation_overlaps_interruption({**idle, field: 'other'}, interruption))

    def test_stale_interruption_retry_reobserves_or_persists_a_provisional_ack(self):
        old = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
               'observed_at_ns': 10, 'observed_boot_id': 'boot', 'text': 'partial'}
        queued = {**old, 'status': 'queued'}
        newer_active = {**old, 'status': 'running', 'native_status': 'busy', 'observed_at_ns': 20}
        fresh = {**old, 'observed_at_ns': 30}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        atomic = live.atomic
        for recaptured in (fresh, OSError('fresh snapshot unavailable')):
            with self.subTest(recaptured=recaptured):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, old, recaptured]
                api.abort.return_value = True

                def fail_attribution(path, value):
                    if path.name == 'metadata.json':
                        raise OSError('attribution write failed')
                    return atomic(path, value)

                with (mock.patch.object(live, 'atomic', side_effect=fail_attribution),
                      self.assertRaisesRegex(OSError, 'attribution write failed')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                live.remember(self.directory, newer_active)
                with (mock.patch.object(worker, 'durable_text', side_effect=OSError('text projection failed')),
                      contextlib.redirect_stderr(io.StringIO())):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(retry.evidence)
                if recaptured != fresh:
                    self.assertEqual(live.read(self.directory)['current_result'], newer_active)
                    self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)
                    live.remember(self.directory, fresh)
                self.assertEqual(live.read(self.directory)['current_result'], {
                    **fresh, **live.batch.timeout_diagnostic(2)})
                api.abort.assert_called_once_with('s')

    def test_queued_ack_with_unavailable_confirmation_retries_as_provisional(self):
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        active = {**queued, 'status': 'running', 'native_status': 'busy'}
        interrupted = {**queued, 'status': 'interrupted'}
        live.atomic(self.turn / 'receipt.json', {'request_id': 'm', 'dispatch_status': 'pending'})
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5, pending_dispatch=self.turn.name)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [queued, OSError('confirmation unavailable'), active]
        api.abort.return_value = True
        with mock.patch.object(live, 'commit_retained_timeout', side_effect=OSError('receipt write unavailable')):
            for expected_posts in (1, 2):
                with self.assertRaisesRegex(OSError, 'receipt write unavailable'):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(api.abort.call_count, expected_posts)
                self.assertIsNone(retry.evidence['result'])
        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        self.assertIsNone(retry.evidence)
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)
        live.remember(self.directory, interrupted)
        self.assertNotIn('reason', live.read(self.directory)['current_result'])
        live.remember(self.directory, {**interrupted, 'execution_observed': True})
        self.assertEqual(live.read(self.directory)['request_cancellation'], timeout)
        self.assertEqual(api.abort.call_count, 2)

    def test_failed_provisional_write_can_enforce_with_unavailable_observation_once(self):
        queued = {'session_id': 's', 'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        for followup, posts in ((TimeoutError('observation unavailable'), 2), ({}, 2), ('observer finished', 1),
                               ({**queued, 'session_id': 'another session'}, 1),
                               ({**queued, 'request_id': 'another request'}, 1),
                               ({**queued, 'status': 'interrupted'}, 1)):
            with self.subTest(followup=followup):
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            current_result=None, pending_timeout_cancellation=None, request_cancellation=None)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                steps = iter((queued, TimeoutError('after abort'), followup))

                def snapshot(*args):
                    step = next(steps)
                    if step == 'observer finished':
                        live.remember(self.directory, {**queued, 'status': 'complete'})
                        raise TimeoutError('snapshot unavailable after concurrent receipt')
                    if isinstance(step, OSError):
                        raise step
                    return step

                api.cancellation_snapshot.side_effect = snapshot
                api.abort.return_value = True
                with mock.patch.object(live, 'commit_retained_timeout', side_effect=OSError('receipt unavailable')):
                    for _ in range(2):
                        with self.assertRaisesRegex(OSError, 'receipt unavailable'):
                            live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(api.abort.call_count, posts)
                self.assertEqual(retry.evidence['request_id'], 'm')
                self.assertIsNone(live.read(self.directory).get('request_cancellation'))
                retry.close()

    def test_initial_interruption_losing_observation_order_keeps_owner_claim(self):
        old = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
               'observation_started_at_ns': 5, 'observed_at_ns': 10, 'observed_boot_id': 'boot', 'text': 'partial'}
        queued = {**old, 'status': 'queued'}
        active = {**old, 'status': 'running', 'native_status': 'busy',
                  'observation_started_at_ns': 2, 'observed_at_ns': 20}
        fresh = {**old, 'observation_started_at_ns': 25, 'observed_at_ns': 30}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [queued, old, fresh]

        def abort(session):
            live.remember(self.directory, active)
            return True

        api.abort.side_effect = abort
        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        self.assertEqual(live.read(self.directory)['current_result'], active)
        self.assertEqual(retry.evidence['result'], old)
        with self.assertRaises(BlockingIOError), live.locked(retry.path, blocking=False):
            pass

        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        api.abort.assert_called_once_with('s')
        self.assertIsNone(retry.evidence)
        self.assertEqual(live.read(self.directory)['current_result'], {**fresh, **live.batch.timeout_diagnostic(2)})

    def test_busy_timeout_ack_retries_failed_metadata_without_a_second_abort(self):
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        busy = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        atomic = live.atomic
        for outcome in ('interrupted', 'complete', 'earlier_manual'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = busy
                api.abort.return_value = True
                terminal = {'request_id': 'm', 'status': 'complete' if outcome == 'complete' else 'interrupted',
                            'native_status': 'idle', 'text': 'output'}
                manual = {'request_id': 'm', 'timeout_seconds': None}

                def fail_attribution(path, value):
                    if path == self.directory / 'metadata.json' and value.get('pending_timeout_cancellation') == timeout:
                        raise OSError('attribution write failed before replace')
                    return atomic(path, value)

                with (mock.patch.object(live, 'atomic', side_effect=fail_attribution),
                      self.assertRaisesRegex(OSError, 'before replace')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(retry.evidence['result'])
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
                with self.assertRaises(BlockingIOError), live.locked(retry.path, blocking=False):
                    pass

                if outcome == 'complete':
                    live.remember(self.directory, terminal)
                if outcome == 'earlier_manual':
                    live.update(self.directory, request_cancellation=manual)
                live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                meta = live.read(self.directory)
                self.assertEqual(meta['request_cancellation'], manual if outcome == 'earlier_manual' else None)
                self.assertEqual(meta.get('pending_timeout_cancellation'), timeout if outcome == 'interrupted' else None)
                self.assertIsNone(retry.evidence)
                with live.locked(retry.path, blocking=False):
                    pass
                if outcome != 'complete':
                    live.remember(self.directory, terminal)
                live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                expected = ({**terminal, **live.batch.timeout_diagnostic(2)} if outcome == 'interrupted' else terminal)
                self.assertEqual(live.read(self.directory)['current_result'], expected)
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
                self.assertIsNone(live.read(self.directory).get('pending_timeout_cancellation'))
                api.abort.assert_called_once_with('s')
                self.assertEqual(api.cancellation_snapshot.call_args_list, [mock.call('s', 'm')] * 2)

    def test_retry_status_ack_survives_initial_metadata_write_without_reposting(self):
        retrying = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'retry'}
        queued = {**retrying, 'status': 'queued', 'native_status': 'idle'}
        interruption = {**retrying, 'status': 'interrupted', 'native_status': 'idle', 'text': 'output'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        atomic = live.atomic
        for observations in ([retrying, TimeoutError('confirmation unavailable')], [queued, retrying]):
            with self.subTest(observations=observations):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = observations
                api.abort.return_value = True

                def fail_metadata(path, value):
                    if path.name == 'metadata.json':
                        raise OSError('metadata unavailable before replace')
                    return atomic(path, value)

                with (mock.patch.object(live, 'atomic', side_effect=fail_metadata),
                      self.assertRaisesRegex(OSError, 'metadata unavailable before replace')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(retry.evidence['result'])
                live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
                self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)
                live.remember(self.directory, interruption)
                self.assertEqual(live.read(self.directory)['current_result'], {
                    **interruption, **live.batch.timeout_diagnostic(2)})
                api.abort.assert_called_once_with('s')
                self.assertEqual(api.cancellation_snapshot.call_count, len(observations))

    def test_failed_busy_receipt_retry_preserves_fallback_and_exact_result_guards(self):
        busy = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial'}
        complete = {**interrupted, 'status': 'complete'}
        assistant_stopped = {**interrupted, 'native_status': 'retry'}
        for fresh in (busy, assistant_stopped, interrupted, complete, {**busy, 'request_id': 'other'},
                      OSError('unavailable')):
            with self.subTest(fresh=fresh):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [busy, busy, fresh]
                api.abort.return_value = True

                with mock.patch.object(live, 'commit_retained_timeout', side_effect=OSError('receipt write unavailable')):
                    with self.assertRaisesRegex(OSError, 'receipt write unavailable'):
                        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                    original = retry.evidence.copy()
                    with self.assertRaisesRegex(OSError, 'receipt write unavailable'):
                        live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)

                self.assertEqual(api.abort.call_count, 2 if fresh in (busy, assistant_stopped)
                                 or isinstance(fresh, OSError) else 1)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
                self.assertIsNone(live.read(self.directory)['pending_timeout_cancellation'])
                if fresh == interrupted:
                    self.assertEqual(retry.evidence, {**original, 'result': interrupted})
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                    self.assertEqual(live.read(self.directory)['current_result']['reason'], 'timeout')
                    api.abort.assert_called_once_with('s')
                elif fresh == complete:
                    self.assertIsNone(retry.evidence)
                else:
                    self.assertEqual(retry.evidence, original)
                retry.close()

    def test_queued_timeout_retains_post_ack_busy_evidence_until_definitive_result(self):
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        busy = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        cancellation = {'request_id': 'm', 'timeout_seconds': 2}
        for outcome in ('interrupted', 'complete', 'manual', 'reenforce'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, manual_abort_uncertain=None,
                            timeout_seconds=2, submitted_at=time.time() - 5)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, busy, busy, busy]
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')
                self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], cancellation)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
                if outcome == 'reenforce':
                    live.enforce_timeout(self.directory, api, 's')
                    self.assertEqual(api.abort.call_count, 2)
                elif outcome == 'manual':
                    with live.locked(self.directory / 'control.lock'):
                        live.cancel_request(self.directory, api, 's', live.read(self.directory))
                    self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], cancellation)
                    self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')
                    self.assertIsNone(live.read(self.directory)['request_cancellation'])
                    live.remember(self.directory, {**queued, 'status': 'interrupted'})
                    latest = live.read(self.directory)
                    self.assertNotIn('reason', latest['current_result'])
                    self.assertEqual(latest['pending_timeout_cancellation'], cancellation)
                else:
                    live.remember(self.directory, {**queued, 'status': outcome})
                    meta = live.read(self.directory)
                    self.assertIsNone(meta['pending_timeout_cancellation'])
                    self.assertEqual(meta['request_cancellation'], cancellation if outcome == 'interrupted' else None)

    def test_timeout_retry_captures_proof_before_metadata_lock_failure(self):
        exact = {'request_id': 'm', 'native_status': 'idle', 'status': 'interrupted'}
        queued = {**exact, 'status': 'queued'}
        active = {**exact, 'status': 'running', 'native_status': 'busy'}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        lock = live.locked
        for before, after in ((queued, exact), (queued, active), (active, TimeoutError('confirmation unavailable')),
                              (queued, {**active, 'execution_observed': True})):
            with self.subTest(before=before, after=after):
                pending_dispatch = self.turn.name if isinstance(after, dict) and after.get('execution_observed') else None
                if pending_dispatch:
                    live.atomic(self.turn / 'receipt.json', {'request_id': 'm', 'dispatch_status': 'pending'})
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, timeout_seconds=2, submitted_at=time.time() - 5,
                            pending_dispatch=pending_dispatch)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [before, after]
                api.abort.return_value = True

                def fail_lock(path, **kwargs):
                    if path.name == 'metadata.lock':
                        raise OSError('metadata lock unavailable')
                    return lock(path, **kwargs)

                with (mock.patch.object(live, 'locked', side_effect=fail_lock),
                      self.assertRaisesRegex(OSError, 'metadata lock unavailable')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(retry.evidence['result'], exact if after == exact else None)
                live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                if after != exact:
                    self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)
                    self.assertIsNone(live.read(self.directory).get('pending_dispatch'))
                    live.remember(self.directory, exact)
                self.assertEqual(live.read(self.directory)['request_cancellation'], timeout)
                api.abort.assert_called_once_with('s')
                self.assertIsNone(retry.evidence)

    def test_deadline_receipt_claim_failure_attempts_one_abort_without_attribution(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        api.abort.side_effect = OSError('native acknowledgement lost')
        with (live.locked(retry.path, blocking=False), contextlib.redirect_stderr(io.StringIO()) as errors,
              self.assertRaisesRegex(OSError, 'native acknowledgement lost')):
            live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
        self.assertIn('attempting native abort without attribution', errors.getvalue())
        api.abort.assert_called_once_with('s')
        api.cancellation_snapshot.assert_called_once_with('s', 'm')
        self.assertIsNone(retry.evidence)
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))

    def test_timeout_attribution_retry_does_not_adopt_ambiguous_or_replaced_evidence(self):
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        atomic = live.atomic
        for outcome in ('dispatch_unconfirmed', 'manual_won', 'turn_advanced'):
            with self.subTest(outcome=outcome):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, latest_turn=self.turn.name,
                            pending_dispatch=self.turn.name if outcome == 'dispatch_unconfirmed' else None,
                            timeout_seconds=2, submitted_at=time.time() - 5)
                retry = live.TimeoutReceiptRetry(self.directory)
                self.addCleanup(retry.close)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, interrupted]
                api.abort.return_value = True

                def fail_attribution(path, value):
                    if path == self.directory / 'metadata.json':
                        raise OSError('attribution write failed before replace')
                    return atomic(path, value)

                with (mock.patch.object(live, 'atomic', side_effect=fail_attribution),
                      self.assertRaisesRegex(OSError, 'before replace')):
                    live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)
                self.assertEqual(bool(retry.evidence), outcome in {'manual_won', 'turn_advanced'})
                if outcome == 'manual_won':
                    live.update(self.directory, request_cancellation={'request_id': 'm', 'timeout_seconds': None})
                live.remember(self.directory, interrupted)
                if outcome == 'turn_advanced':
                    live.update(self.directory, latest_turn='replacement', submitted_at=time.time())
                live.enforce_timeout(self.directory, api, 's', timeout_retry=retry)

                self.assertIsNone(retry.evidence)
                with live.locked(retry.path, blocking=False):
                    pass
                api.abort.assert_called_once_with('s')
                self.assertEqual(live.read(self.directory)['current_result'], interrupted)
                self.assertIsNone((live.read(self.directory).get('request_cancellation') or {}).get('timeout_seconds'))

    def test_followup_cannot_overtake_owner_timeout_receipt(self):
        from argparse import Namespace
        import hashlib
        live.atomic(self.turn / 'receipt.json', {'submission_id': 'original',
            'task_sha256': hashlib.sha256(b'first task').hexdigest(), 'request_id': 'm',
            'stage_status': 'staged', 'dispatch_status': 'confirmed'})
        original = live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial output'}
        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        owner_api = mock.Mock()
        owner_api.cancellation_snapshot.side_effect = [{'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}, interrupted]
        atomic = live.atomic

        def abort(session):
            with self.assertRaises(BlockingIOError), live.locked(retry.path, blocking=False):
                pass
            return True

        def fail_attribution(path, value):
            if path == self.directory / 'metadata.json' and value.get('pending_timeout_cancellation') == timeout:
                raise OSError('attribution write failed before replace')
            return atomic(path, value)

        owner_api.abort.side_effect = abort
        with (mock.patch.object(live, 'atomic', side_effect=fail_attribution),
              self.assertRaisesRegex(OSError, 'before replace')):
            live.enforce_timeout(self.directory, owner_api, 's', timeout_retry=retry)

        caller_api = mock.Mock()
        caller_api.snapshot.return_value = interrupted
        caller_api.stage.return_value = ('next', {})
        controls = Namespace(max_steps=5)
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=caller_api),
              mock.patch.object(live, 'signal_owned') as stop):
            with worker.credit_lock():
                worker.credit_save(False, None)
            self.assertTrue(live.send(self.directory, 'first task', 'original', controls=controls)['already_submitted'])
            for override in (None, controls):
                with self.assertRaisesRegex(ValueError, 'still saving a timeout receipt'):
                    live.send(self.directory, 'new task', 'followup', controls=override)
            for action in ('cancel', 'shutdown'):
                with self.assertRaisesRegex(ValueError, 'still saving a timeout receipt'):
                    live.main([action, self.directory.name])
            self.assertEqual(caller_api.mock_calls, [])
            stop.assert_not_called()
            self.assertEqual(live.read(self.directory), original)
            self.assertEqual(list(self.directory.glob('turn-*')), [self.turn])

            live.enforce_timeout(self.directory, owner_api, 's', timeout_retry=retry)
            self.assertEqual(live.read(self.directory)['request_cancellation'], timeout)
            self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
            self.assertEqual(live.send(self.directory, 'new task', 'followup')['request_id'], 'next')

        owner_api.abort.assert_called_once_with('s')
        caller_api.stage.assert_called_once()
        caller_api.dispatch.assert_called_once_with('s', 'next', {})
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)

    def test_shutdown_can_stop_after_durable_timeout_attribution_despite_text_failure(self):
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial output'}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        retry = live.TimeoutReceiptRetry(self.directory)
        self.addCleanup(retry.close)
        owner_api = mock.Mock()
        owner_api.cancellation_snapshot.side_effect = [{'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}, interrupted]
        caller_api = mock.Mock()
        caller_api.abort.return_value = False
        caller_api.cancellation_status.return_value = 'idle'
        caller_api.cancellation_snapshot.return_value = interrupted
        sync_directory = worker.sync_directory
        durable_text = worker.durable_text

        def abort_with_racing_receipt(session):
            # The observer's first write succeeds before the owner tries to refresh result.txt.
            with mock.patch.object(worker, 'durable_text', side_effect=durable_text):
                live.remember(self.directory, interrupted)
            return True

        owner_api.abort.side_effect = abort_with_racing_receipt

        def stop(*args):
            self.publish_stopped_while_signalling()
            return True

        def fail_metadata_sync(path):
            if path == self.directory:
                raise OSError('metadata sync unavailable')
            return sync_directory(path)

        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=caller_api),
              mock.patch.object(worker, 'durable_text', side_effect=OSError('result.txt unavailable')),
              mock.patch.object(live, 'signal_owned', side_effect=stop) as signal_owned,
              contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO()) as errors):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with self.assertRaisesRegex(OSError, 'result.txt unavailable'):
                live.enforce_timeout(self.directory, owner_api, 's', timeout_retry=retry)
            self.assertEqual(live.read(self.directory)['request_cancellation'], timeout)
            self.assertIsNotNone(retry.evidence)
            with self.assertRaisesRegex(ValueError, 'still saving a timeout receipt'):
                live.send(self.directory, 'new task', 'followup')
            with mock.patch.object(worker, 'sync_directory', side_effect=fail_metadata_sync):
                with self.assertRaisesRegex(ValueError, 'shutdown abort was not sent: metadata sync unavailable'):
                    live.main(['shutdown', self.directory.name])
            live.update(self.directory, pending_dispatch=self.turn.name)
            with self.assertRaisesRegex(ValueError, 'still saving a timeout receipt'):
                live.main(['shutdown', self.directory.name])
            live.update(self.directory, pending_dispatch=None)
            self.assertEqual(caller_api.mock_calls, [])
            signal_owned.assert_not_called()

            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)

        self.assertEqual(json.loads(output.getvalue())['status'], 'stopped')
        self.assertIn('result.txt unavailable', errors.getvalue())
        self.assertEqual(live.read(self.directory)['request_cancellation'], timeout)
        owner_api.abort.assert_called_once_with('s')
        caller_api.stage.assert_not_called()
        caller_api.dispatch.assert_not_called()
        caller_api.abort.assert_called_once_with('s')
        signal_owned.assert_called_once()

    def test_deadline_rechecks_grace_only_idle_but_preserves_request_attributed_failure(self):
        grace = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                 'incomplete_reason': 'dispatched_without_execution'}
        active = {'request_id': 'm', 'status': 'running', 'native_status': 'busy', 'execution_observed': True}
        timeout = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                    pending_timeout_cancellation=timeout)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [grace, active, active]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_not_called()
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)
        self.assertEqual(live.read(self.directory)['current_result'], grace)
        live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_called_once_with('s')
        live.remember(self.directory, active)
        self.assertEqual(live.read(self.directory)['current_result'], active)
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], timeout)

        starting_execution = {**active, 'status': 'queued', 'native_status': 'idle'}
        live.remember(self.directory, grace)
        live.remember(self.directory, starting_execution)
        self.assertEqual(live.read(self.directory)['current_result'], starting_execution)

        error = {**grace, 'error': {'name': 'UnknownModel'},
                 'error_attribution': 'explicit_message_id'}
        live.update(self.directory, request_cancellation=None, pending_timeout_cancellation=timeout)
        live.remember(self.directory, error)
        live.remember(self.directory, active)
        api.reset_mock()
        live.enforce_timeout(self.directory, api, 's')
        self.assertEqual(api.mock_calls, [])
        self.assertEqual(live.read(self.directory)['current_result'], error)
        self.assertIsNone(live.read(self.directory)['pending_timeout_cancellation'])

    def test_timeout_retries_after_queued_idle_ack_and_attributes_only_when_interrupted(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [
            {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'},
            {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'},
            {'request_id': 'm', 'status': 'running', 'native_status': 'busy'},
            {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'},
        ]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))
        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(api.abort.call_count, 2)
        self.assertEqual(live.read(self.directory)['request_cancellation'],
                         {'request_id': 'm', 'timeout_seconds': 2})

    def test_timeout_attributes_queued_request_interrupted_by_abort(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'error': {'name': 'MessageAbortedError'}, 'text': 'partial output'}
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [queued, interrupted]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(api.cancellation_snapshot.call_args_list,
                         [mock.call('s', 'm'), mock.call('s', 'm')])
        self.assertEqual(live.read(self.directory)['request_cancellation'],
                         {'request_id': 'm', 'timeout_seconds': 2})
        self.assertEqual(live.read(self.directory)['current_result'],
                         {**interrupted, **live.batch.timeout_diagnostic(2)})
        self.assertEqual((self.turn / 'result.txt').read_text(), 'partial output')

    def test_queued_timeout_recovers_interruption_after_confirmation_failure(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'error': {'name': 'MessageAbortedError'}, 'text': 'partial output'}
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [queued, OSError('confirmation unavailable')]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))

        reattached = mock.Mock()
        reattached.snapshot.return_value = interrupted
        with mock.patch.object(live, 'client', return_value=reattached):
            self.assertEqual(live.status(self.directory).get('reason'), 'timeout')

        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        meta = live.read(self.directory)
        self.assertEqual(meta['request_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
        self.assertIsNone(meta.get('pending_timeout_cancellation'))
        self.assertEqual(meta['current_result'], expected)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])

    def test_queued_timeout_amends_interruption_retained_during_failed_confirmation(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial output'}
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [queued, OSError('confirmation unavailable')]

        def abort(session):
            live.remember(self.directory, interrupted)
            return True

        api.abort.side_effect = abort
        live.enforce_timeout(self.directory, api, 's')

        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        self.assertEqual(live.read(self.directory)['current_result'], expected)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])

    def test_queued_timeout_retries_after_confirmation_failure(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        running = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [
            queued, ValueError('confirmation unavailable'), queued, queued, running, {**queued, 'status': 'interrupted'}]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')
        live.remember(self.directory, {'request_id': 'other', 'status': 'interrupted'})
        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(api.abort.call_count, 2)
        meta = live.read(self.directory)
        self.assertIsNone(meta.get('request_cancellation'))
        self.assertEqual(meta['pending_timeout_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})

        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(api.abort.call_count, 3)
        meta = live.read(self.directory)
        self.assertEqual(meta['request_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
        self.assertIsNone(meta.get('pending_timeout_cancellation'))

    def test_queued_timeout_discards_acknowledgement_without_qualified_interruption(self):
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        for status in ('complete', 'failed'):
            with self.subTest(status=status):
                receipt = self.turn / 'receipt.json'
                live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'pending'})
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            current_result=None, pending_dispatch=self.turn.name, server_lifecycle='stopped')
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, OSError('confirmation unavailable')]
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')

                result = {'request_id': 'm', 'status': status}
                live.remember(self.directory, result)
                self.assertIsNotNone(live.read(self.directory).get('pending_timeout_cancellation'))
                self.assertEqual(live.status(self.directory)['failure_reason'], 'dispatch_unconfirmed')
                live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'confirmed'})
                self.assertEqual(live.status(self.directory)['status'], status)

                meta = live.read(self.directory)
                self.assertIsNone(meta.get('pending_timeout_cancellation'))
                self.assertIsNone(meta.get('request_cancellation'))
                self.assertEqual(meta['current_result'], result)

    def test_queued_timeout_waits_for_exact_dispatch_confirmation(self):
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial output',
                       'observed_boot_id': 'fixture', 'observed_at_ns': 20}
        for proof, confirmation in (('native_execution', OSError('confirmation unavailable')),
                                    ('native_acknowledgement', interrupted)):
            with self.subTest(proof=proof, confirmation=confirmation):
                receipt = self.turn / 'receipt.json'
                live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'pending'})
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            current_result=None, pending_dispatch=self.turn.name,
                            request_cancellation=None, pending_timeout_cancellation=None,
                            server_lifecycle='stopped')
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, confirmation]
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')

                live.remember(self.directory, queued)
                live.remember(self.directory, interrupted)
                live.remember(self.directory, {**interrupted, 'execution_observed': True, 'observed_at_ns': 15})
                live.remember(self.directory, {**interrupted, 'execution_observed': True, 'request_id': 'other'})
                pending = live.read(self.directory)
                self.assertEqual(pending['pending_dispatch'], self.turn.name)
                self.assertEqual(pending['pending_timeout_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
                self.assertIsNone(pending['request_cancellation'])
                self.assertEqual(live.status(self.directory)['failure_reason'], 'dispatch_unconfirmed')
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), interrupted)

                if proof == 'native_execution':
                    interrupted_with_proof = {**interrupted, 'execution_observed': True}
                    live.remember(self.directory, interrupted_with_proof)
                else:
                    # Emulate a crash after the exact HTTP acknowledgement reached the receipt.
                    live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'confirmed',
                                          'dispatch_confirmation': proof})
                    interrupted_with_proof = interrupted
                expected = {**interrupted_with_proof, **live.batch.timeout_diagnostic(2)}
                self.assertEqual(live.status(self.directory).get('reason'), 'timeout')
                meta = live.read(self.directory)
                self.assertIsNone(meta['pending_dispatch'])
                self.assertIsNone(meta['pending_timeout_cancellation'])
                self.assertEqual(meta['current_result'], expected)
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
                self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])

    def test_visible_dispatch_confirmation_requires_turn_sync_before_recovery(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial'}
        live.update(self.directory, pending_dispatch=self.turn.name, server_lifecycle='stopped',
                    pending_timeout_cancellation=pending, current_result=interrupted)
        live.atomic(self.turn / 'receipt.json', {'request_id': 'm', 'dispatch_status': 'confirmed'})
        with (mock.patch.object(worker, 'sync_directory', side_effect=OSError('turn sync unavailable')) as sync,
              self.assertRaisesRegex(OSError, 'turn sync unavailable')):
            live.status(self.directory)
        sync.assert_called_once_with(self.turn)
        meta = live.read(self.directory)
        self.assertEqual(meta['pending_dispatch'], self.turn.name)
        self.assertEqual(meta['pending_timeout_cancellation'], pending)
        self.assertEqual(meta['current_result'], interrupted)
        self.assertEqual(live.status(self.directory)['reason'], 'timeout')
        self.assertIsNone(live.read(self.directory)['pending_dispatch'])

    def test_competing_manual_abort_preserves_unresolved_queued_timeout_without_attribution(self):
        queued = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}

        def stopped(*args):
            self.publish_stopped_while_signalling()
            return True

        for action, pre_abort, receipt_request in (
                ('cancel', OSError('transport unavailable'), None),
                ('shutdown', interrupted, 'm'),
                ('cancel', {**interrupted, 'execution_observed': True}, 'other')):
            with self.subTest(action=action, pre_abort=pre_abort, receipt_request=receipt_request):
                pending_dispatch = self.turn.name if receipt_request else None
                if pending_dispatch:
                    live.atomic(self.turn / 'receipt.json', {'request_id': receipt_request, 'dispatch_status': 'pending'})
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            current_result=None, request_cancellation=None, stop_requested=False,
                            server_lifecycle='running', pending_dispatch=pending_dispatch, manual_abort_uncertain=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [queued, OSError('confirmation unavailable')]
                api.abort.return_value = True
                live.enforce_timeout(self.directory, api, 's')
                self.assertIsNotNone(live.read(self.directory).get('pending_timeout_cancellation'))

                def abort(session):
                    self.assertEqual(api.cancellation_snapshot.call_count, 3)
                    self.assertEqual(live.read(self.directory)['pending_timeout_cancellation']['request_id'], 'm')
                    self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')
                    live.remember(self.directory, interrupted)
                    self.assertEqual(live.read(self.directory)['current_result'], interrupted)
                    return True

                api.abort.side_effect = abort
                api.cancellation_snapshot.side_effect = [pre_abort, interrupted, interrupted]
                api.cancellation_status.return_value = 'idle'
                with (mock.patch.object(worker, 'STATE', self.root),
                      mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned', side_effect=stopped) as signal_owned,
                      contextlib.redirect_stdout(io.StringIO())):
                    if action == 'shutdown':
                        with self.assertRaisesRegex(ValueError, 'exact terminal evidence is required'):
                            live.main([action, self.directory.name])
                        signal_owned.assert_not_called()
                    else:
                        self.assertEqual(live.main([action, self.directory.name]), 0)

                meta = live.read(self.directory)
                self.assertIsNone(meta['request_cancellation'])
                self.assertEqual(meta.get('pending_dispatch'), pending_dispatch)
                self.assertEqual(meta['pending_timeout_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
                self.assertEqual(meta['manual_abort_uncertain'], 'm')
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), interrupted)
                api.snapshot.assert_not_called()
                if not pending_dispatch:
                    live.update(self.directory, server_lifecycle='stopped')
                    with (mock.patch.object(worker, 'STATE', self.root), contextlib.redirect_stdout(io.StringIO())):
                        self.assertEqual(live.main(['cancel', self.directory.name]), 0)
                    meta = live.read(self.directory)
                    self.assertIsNone(meta['pending_timeout_cancellation'])
                    self.assertIsNone(meta['manual_abort_uncertain'])
                    self.assertIsNone(meta['request_cancellation'])
                    self.assertEqual(meta['current_result'], interrupted)

    def test_explicit_abort_preserves_proven_queued_timeout(self):
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial output',
                       'error': {'name': 'MessageAbortedError'}}
        cancellation = {'request_id': 'm', 'timeout_seconds': 2}
        for proof in ('retained', 'dispatch_receipt', 'retained_execution', 'snapshot', 'racing_observer'):
            with self.subTest(proof=proof):
                observed = ({**interrupted, 'execution_observed': True}
                            if proof in ('retained_execution', 'snapshot') else interrupted)
                expected = {**observed, **live.batch.timeout_diagnostic(2)}
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, pending_dispatch=None)
                if proof in ('retained', 'dispatch_receipt', 'retained_execution'):
                    live.remember(self.directory, observed)
                if proof in ('dispatch_receipt', 'retained_execution', 'snapshot'):
                    live.atomic(self.turn / 'receipt.json', {'request_id': 'm',
                        'dispatch_status': 'confirmed' if proof == 'dispatch_receipt' else 'pending'})
                    live.update(self.directory, pending_dispatch=self.turn.name)
                live.update(self.directory, pending_timeout_cancellation=cancellation)
                api = mock.Mock()

                def snapshot(session, request_id):
                    if proof == 'racing_observer':
                        live.remember(self.directory, interrupted)
                        raise OSError('transport unavailable')
                    return observed

                def abort(session):
                    meta = live.read(self.directory)
                    self.assertEqual(meta['request_cancellation'], cancellation)
                    self.assertIsNone(meta['pending_timeout_cancellation'])
                    self.assertIsNone(meta.get('pending_dispatch'))
                    self.assertEqual(meta['current_result'], expected)
                    self.assertEqual(api.cancellation_snapshot.call_count, 1 if proof in ('snapshot', 'racing_observer') else 0)
                    return True

                api.cancellation_snapshot.side_effect = snapshot
                api.abort.side_effect = abort
                with live.locked(self.directory / 'control.lock'):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))

                api.abort.assert_called_once_with('s')
                api.cancellation_snapshot.assert_called_with('s', 'm')
                api.snapshot.assert_not_called()
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
                self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])

    def test_timeout_after_queued_abort_preserves_manual_cancellation(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                    request_cancellation={'request_id': 'm', 'timeout_seconds': None})
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [
            {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'},
            {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
             'error': {'name': 'MessageAbortedError'}},
        ]
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(live.read(self.directory)['request_cancellation'],
                         {'request_id': 'm', 'timeout_seconds': None})
        self.assertNotIn('reason', live.read(self.directory)['current_result'])

    def test_timeout_diagnostic_survives_late_wait_and_distinct_send(self):
        api = mock.Mock()
        active = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'error': {'name': 'MessageAbortedError', 'data': {'message': 'Aborted'}},
                       'text': 'partial output'}
        api.cancellation_snapshot.return_value = active
        api.snapshot.return_value = active
        api.abort.return_value = True
        api.wait.return_value = interrupted
        live.update(self.directory, timeout_seconds=600, submitted_at=time.time() - 601)
        live.enforce_timeout(self.directory, api, 's')

        with mock.patch.object(live, 'client', return_value=api):
            result = live.wait(self.directory)
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(result['error'], interrupted['error'])
        self.assertEqual(result['text'], 'partial output')
        self.assertEqual((result['reason'], result['timeout_seconds']), ('timeout', 600))
        self.assertIn('Existing edits remain in the worktree.', result['message'])
        self.assertEqual(json.loads((self.turn / 'status.json').read_text())['reason'], 'timeout')

        live.update(self.directory, server_lifecycle='stopped')
        self.assertEqual(live.status(self.directory)['reason'], 'timeout')
        with mock.patch.object(worker, 'STATE', self.root), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(live.main(['wait', self.directory.name]), 124)
        self.assertEqual(json.loads(output.getvalue())['reason'], 'timeout')

        api.snapshot.return_value = interrupted
        api.stage.return_value = ('next', {})
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
                mock.patch.object(live, 'client', return_value=api)):
            with worker.credit_lock():
                worker.credit_save(False, None)
            self.assertEqual(live.send(self.directory, 'new task', 'new')['request_id'], 'next')
        self.assertIsNone(live.read(self.directory)['request_cancellation'])
        self.assertNotIn('reason', live.wait(self.directory, 'm'))
        live.remember(self.directory, {**interrupted, 'request_id': 'next'})
        self.assertNotIn('reason', live.status(self.directory))
        self.assertEqual(json.loads((self.turn / 'status.json').read_text())['reason'], 'timeout')

    def test_timeout_amends_interruption_retained_during_abort(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'error': {'name': 'MessageAbortedError'}, 'text': 'partial output'}
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}

        def abort(session):
            live.remember(self.directory, interrupted)
            return True

        api.abort.side_effect = abort
        live.enforce_timeout(self.directory, api, 's')

        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        meta = live.read(self.directory)
        self.assertEqual(meta['request_cancellation'], {'request_id': 'm', 'timeout_seconds': 2})
        self.assertEqual(meta['current_result'], expected)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        self.assertEqual((self.turn / 'result.txt').read_text(), interrupted['text'])

    def test_timeout_projection_failure_preserves_metadata_and_repairs_on_status(self):
        cancellation = {'request_id': 'm', 'timeout_seconds': 2}
        interruption = {'request_id': 'm', 'status': 'interrupted', 'text': 'retained text'}
        atomic = live.atomic
        status_path = self.turn / 'status.json'
        for source, lifecycle in (('retained', 'stopped'), ('fresh', 'running')):
            with self.subTest(source=source, lifecycle=lifecycle):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=None, server_lifecycle=lifecycle,
                            timeout_seconds=2, submitted_at=time.time() - 5)
                if source == 'retained':
                    result = interruption
                    api = mock.Mock()
                    api.cancellation_snapshot.side_effect = [
                        {'request_id': 'm', 'status': 'running', 'native_status': 'busy'},
                        TimeoutError('confirmation unavailable')]

                    def abort(session):
                        live.remember(self.directory, interruption)
                        return True

                    api.abort.side_effect = abort
                else:
                    live.remember(self.directory, interruption)
                    live.update(self.directory, pending_timeout_cancellation=cancellation)
                    result = {**interruption, 'text': 'fresh text'}

                expected = {**result, **live.batch.timeout_diagnostic(2)}
                faults = []

                def fail_projection(path, value):
                    if path == status_path and value == expected:
                        meta = live.read(self.directory)
                        self.assertEqual(meta['request_cancellation'], cancellation)
                        self.assertEqual(meta['current_result'], expected)
                        self.assertEqual((self.turn / 'result.txt').read_text(), result['text'])
                        faults.append(path)
                        raise OSError('status projection write failed')
                    return atomic(path, value)

                with mock.patch.object(live, 'atomic', side_effect=fail_projection):
                    if source == 'retained':
                        live.enforce_timeout(self.directory, api, 's')
                    else:
                        live.remember(self.directory, result)

                self.assertEqual(faults, [status_path])
                self.assertEqual(json.loads(status_path.read_text()), interruption)
                with mock.patch.object(live, 'client', side_effect=OSError('native unavailable')) as client:
                    self.assertEqual(live.status(self.directory).get('reason'), 'timeout')
                self.assertEqual(client.call_count, 0 if lifecycle == 'stopped' else 1)
                self.assertEqual(json.loads(status_path.read_text()), expected)

    def test_passive_timeout_settlement_persists_metadata_before_either_projection(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        active = {'request_id': 'm', 'status': 'running', 'native_status': 'busy', 'text': 'prior output'}
        interrupted = {**active, 'status': 'interrupted', 'native_status': 'idle', 'text': 'final partial'}
        expected = {**interrupted, **worker.timeout_diagnostic(2)}
        atomic = live.atomic
        write_text = worker.durable_text
        api = mock.Mock()

        def assert_authoritative():
            meta = live.read(self.directory)
            self.assertEqual(meta['current_result'], expected)
            self.assertEqual(meta['request_cancellation'], pending)
            self.assertIsNone(meta['pending_timeout_cancellation'])

        for projection in ('text', 'status'):
            with self.subTest(projection=projection):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=pending)
                live.remember(self.directory, active)

                def fail_status(path, value):
                    if projection == 'status' and path == self.turn / 'status.json':
                        assert_authoritative()
                        raise OSError('status projection unavailable')
                    atomic(path, value)

                def fail_text(path, text):
                    if projection == 'text' and path == self.turn / 'result.txt':
                        assert_authoritative()
                        raise OSError('text projection unavailable')
                    write_text(path, text)

                with (mock.patch.object(live, 'atomic', side_effect=fail_status),
                      mock.patch.object(worker, 'durable_text', side_effect=fail_text),
                      mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
                      mock.patch.object(live, 'client', return_value=api)):
                    worker.credit_save(False, None)
                    if projection == 'text':
                        with self.assertRaisesRegex(OSError, 'text projection unavailable'):
                            live.remember(self.directory, interrupted)
                    else:
                        live.remember(self.directory, interrupted)
                    assert_authoritative()
                    with self.assertRaisesRegex(ValueError, 'no task was staged'):
                        live.send(self.directory, 'follow-up')
                with mock.patch.object(live, 'client', side_effect=OSError('native unavailable')):
                    self.assertEqual(live.status(self.directory)['text'], 'final partial')
                self.assertEqual((self.turn / 'result.txt').read_text(), 'final partial')
                self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        api.stage.assert_not_called()

    def test_timeout_projection_repair_does_not_touch_superseded_turn(self):
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'old'}
        live.remember(self.directory, interrupted)
        live.update(self.directory, current_result={**interrupted, **live.batch.timeout_diagnostic(2)},
                    request_cancellation={'request_id': 'm', 'timeout_seconds': 2}, server_lifecycle='stopped')
        next_turn = self.directory / 'turn-two'
        next_turn.mkdir()
        next_result = {'request_id': 'next', 'status': 'running', 'text': ''}
        live.atomic(next_turn / 'status.json', next_result)
        original_lock = live.locked

        @contextlib.contextmanager
        def advancing_lock(path, **kwargs):
            with original_lock(path, **kwargs):
                self.assertEqual(path.name, 'metadata.lock')
                meta = live.read(self.directory)
                meta.update(current_request_id='next', latest_turn=next_turn.name, current_result=next_result,
                            request_cancellation=None)
                live.atomic(self.directory / 'metadata.json', meta)
                yield

        with mock.patch.object(live, 'locked', side_effect=advancing_lock):
            live.status(self.directory)

        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), interrupted)
        self.assertEqual(json.loads((next_turn / 'status.json').read_text()), next_result)

    def test_timeout_cannot_override_first_manual_cancellation(self):
        api = mock.Mock()
        api.abort.return_value = True
        result = {'request_id': 'm', 'status': 'interrupted', 'error': {'name': 'MessageAbortedError'}}
        api.cancellation_snapshot.return_value = result
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'client', return_value=api),
                contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(live.main(['cancel', self.directory.name]), 0)
        api.cancellation_snapshot.assert_called_once_with('s', 'm')
        api.snapshot.assert_not_called()
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_called_once_with('s')
        self.assertEqual(live.read(self.directory)['request_cancellation'],
                         {'request_id': 'm', 'timeout_seconds': None})
        self.assertEqual(live.read(self.directory)['current_result'], result)
        self.assertNotIn('reason', live.wait_result(self.directory, result, 'm'))

    def test_unconfirmed_manual_abort_does_not_mask_later_timeout(self):
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.side_effect = [
            {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'},
            {'request_id': 'm', 'status': 'running', 'native_status': 'busy'},
            {'request_id': 'm', 'status': 'running', 'native_status': 'busy'},
        ]
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'client', return_value=api),
                contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(live.main(['cancel', self.directory.name]), 0)
        api.cancellation_snapshot.assert_called_once_with('s', 'm')
        api.snapshot.assert_not_called()
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))

        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        live.enforce_timeout(self.directory, api, 's')
        result = {'request_id': 'm', 'status': 'interrupted', 'error': {'name': 'MessageAbortedError'}}
        live.remember(self.directory, result)
        self.assertEqual(api.abort.call_count, 2)
        self.assertEqual(live.wait_result(self.directory, result, 'm')['reason'], 'timeout')

    def test_timeout_respects_recently_completed_or_aborted_native_request(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        api = mock.Mock()
        for status in ('complete', 'interrupted'):
            with self.subTest(status=status):
                live.update(self.directory, current_result=None)
                result = {'request_id': 'm', 'status': status, 'native_status': 'idle'}
                api.cancellation_snapshot.return_value = result
                live.enforce_timeout(self.directory, api, 's')
                api.abort.assert_not_called()
                self.assertEqual(live.read(self.directory)['current_result'], result)

    def test_timeout_acknowledgement_does_not_relabel_concurrent_completion(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        result = {'request_id': 'm', 'status': 'complete', 'native_status': 'idle', 'text': 'finished'}

        def abort(session):
            live.remember(self.directory, result)
            return True

        api.abort.side_effect = abort
        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(live.read(self.directory)['current_result'], result)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), result)
        api.snapshot.return_value = result
        with mock.patch.object(live, 'client', return_value=api):
            self.assertNotIn('reason', live.wait(self.directory))

    def test_timeout_does_not_claim_ambiguous_native_abort(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = OSError('cannot observe')
        api.abort.return_value = True
        live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_called_once_with('s')
        result = {'request_id': 'm', 'status': 'interrupted'}
        live.remember(self.directory, result)
        self.assertNotIn('reason', live.wait_result(self.directory, result, 'm'))

    def test_cancellation_observation_bounds_stalled_and_trickling_http(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        expected_auth = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp').authorization

        class NativeFixture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.server.observed.append((self.path, self.headers.get('Authorization')))
                mode = self.server.mode
                if mode == 'headers' or (mode == 'post_ack' and self.server.aborts):
                    self.server.release.wait(3)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                if mode == 'body':
                    for _ in range(60):
                        if self.server.release.wait(0.05):
                            return
                        try:
                            self.wfile.write(b' ')
                        except OSError:
                            self.server.disconnected.set()
                            return
                    return
                if self.path.startswith('/session/s/message?'):
                    data = [{'info': {'id': 'm', 'role': 'user'}, 'parts': []}]
                    if mode == 'complete':
                        data.append({'info': {'id': 'n', 'role': 'assistant', 'parentID': 'm',
                                              'finish': 'stop', 'time': {'completed': 1}},
                                     'parts': [{'type': 'text', 'text': 'finished'}]})
                elif self.path.startswith('/question?'):
                    data = []
                else:
                    data = {}
                self.wfile.write(json.dumps(data).encode())

            def do_POST(self):
                self.server.aborts.append((self.path, self.headers.get('Authorization')))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'true')

        for mode in ('headers', 'body', 'post_ack', 'complete', 'confirmed_idle'):
            with self.subTest(mode=mode), ThreadingHTTPServer(('127.0.0.1', 0), NativeFixture) as server:
                live.update(self.directory, current_result=None, pending_timeout_cancellation=None)
                server.mode, server.observed, server.aborts = mode, [], []
                server.release = threading.Event()
                server.disconnected = threading.Event()
                thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02})
                thread.start()
                try:
                    api = transport.NativeClient(f'http://127.0.0.1:{server.server_port}', 'fixture', '/tmp')
                    if mode == 'confirmed_idle':
                        api.note_dispatch('s', 'm', time.time() - transport.DISPATCH_GRACE_SECONDS - 1)
                    snapshot = api.cancellation_snapshot
                    observations = []

                    def timed_snapshot(session, request_id):
                        started = time.monotonic()
                        expired = False
                        try:
                            return snapshot(session, request_id)
                        except TimeoutError:
                            expired = True
                            raise
                        finally:
                            observations.append((expired, time.monotonic() - started))

                    with mock.patch.object(api, 'cancellation_snapshot', side_effect=timed_snapshot):
                        live.enforce_timeout(self.directory, api, 's')
                    expected_timeouts = {'headers': [True], 'body': [True], 'post_ack': [False, True]}
                    self.assertEqual([expired for expired, _ in observations], expected_timeouts.get(mode, [False]))
                    for _, elapsed in observations:
                        self.assertLess(elapsed, transport.CANCELLATION_SNAPSHOT_SECONDS + 1)
                    self.assertTrue(server.observed)
                    self.assertTrue(all(auth == expected_auth for _, auth in server.observed))
                    meta = live.read(self.directory)
                    self.assertIsNone(meta.get('request_cancellation'))
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        if mode == 'complete':
                            self.assertEqual(server.aborts, [])
                            self.assertEqual(meta['current_result']['text'], 'finished')
                        elif mode == 'confirmed_idle':
                            self.assertEqual(server.aborts, [])
                            self.assertEqual(meta['current_result']['incomplete_reason'], 'dispatched_without_execution')
                        else:
                            self.assertEqual(len(server.aborts), 1)
                            path, auth = server.aborts[0]
                            self.assertTrue(path.startswith('/session/s/abort?'))
                            self.assertEqual(auth, expected_auth)
                            self.assertIsNone(meta.get('current_result'))
                            if mode == 'post_ack':
                                self.assertEqual(meta.get('pending_timeout_cancellation'),
                                                 {'request_id': 'm', 'timeout_seconds': 2})
                            else:
                                self.assertIsNone(meta.get('pending_timeout_cancellation'))
                    if mode == 'body':
                        self.assertTrue(server.disconnected.wait(0.75))
                finally:
                    server.release.set()
                    server.shutdown()
                    thread.join()

    def test_shutdown_bounds_trickling_status_before_and_after_failed_snapshot(self):
        retained = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        live.remember(self.directory, retained)

        class NativeFixture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.server.posts.append(self.path.split('?')[0])
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'false')

            def do_GET(self):
                path = self.path.split('?')[0]
                self.server.reads.append((path, self.headers.get('Authorization')))
                if path == '/question':
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'[]')
                    return
                if path != '/session/status':
                    self.send_error(500)
                    return
                self.send_response(200)
                self.end_headers()
                if self.server.fail_recheck and not any(read == '/question' for read, _ in self.server.reads):
                    self.wfile.write(b'{"s":{"type":"idle"}}')
                    return
                for _ in range(60):
                    if self.server.release.wait(0.05):
                        return
                    try:
                        self.wfile.write(b' ')
                    except OSError:
                        self.server.disconnected.set()
                        return

        for fail_recheck in (False, True):
            with self.subTest(fail_recheck=fail_recheck), ThreadingHTTPServer(('127.0.0.1', 0), NativeFixture) as server:
                server.fail_recheck = fail_recheck
                server.reads, server.posts = [], []
                server.release, server.disconnected = threading.Event(), threading.Event()
                thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02})
                thread.start()
                try:
                    api = transport.NativeClient(f'http://127.0.0.1:{server.server_port}', 'fixture', '/tmp')
                    durations = []

                    def timed_status(observe):
                        def check(session_id, *, deadline):
                            started = time.monotonic()
                            try:
                                return observe(session_id, deadline=deadline)
                            finally:
                                durations.append((deadline, time.monotonic() - started))
                        return check

                    error = 'cleanup not confirmed on recheck' if fail_recheck else 'cleanup not confirmed'
                    with (mock.patch.object(worker, 'STATE', self.root),
                          mock.patch.object(live, 'client', return_value=api),
                          mock.patch.object(live, 'SHUTDOWN_IDLE_SECONDS', 1.45),
                          mock.patch.object(api, 'cancellation_status', side_effect=timed_status(api.cancellation_status)),
                          mock.patch.object(api, 'cancellation_shutdown_idle',
                                            side_effect=timed_status(api.cancellation_shutdown_idle)),
                          mock.patch.object(live, 'signal_owned') as stopped,
                          contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, error)):
                        live.main(['shutdown', self.directory.name])
                    self.assertEqual(server.posts, ['/session/s/abort'])
                    if fail_recheck:
                        # The bounded snapshot starts with questions/state; a
                        # trickling first state read aborts before history.
                        paths = ['/session/status', '/question', '/session/status', '/session/status']
                        self.assertEqual(server.reads[:len(paths)], [(path, api.authorization) for path in paths])
                    else:
                        self.assertEqual(server.reads[0], ('/session/status', api.authorization))
                        self.assertTrue(all(call == ('/session/status', api.authorization) for call in server.reads))
                    self.assertGreaterEqual(len(durations), 2 if fail_recheck else 1)
                    self.assertEqual(len({deadline for deadline, _ in durations}), 1)
                    for _, elapsed in durations:
                        self.assertLess(elapsed, transport.CANCELLATION_SNAPSHOT_SECONDS + 1)
                    self.assertTrue(server.disconnected.wait(0.75))
                    self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')
                    stopped.assert_not_called()
                    with live.locked(self.directory / 'control.lock', blocking=False):
                        pass
                finally:
                    server.release.set()
                    server.shutdown()
                    thread.join()

    def test_timeout_revalidates_retained_provisional_idle_after_deadline(self):
        for reason in ('idle_unfinished_assistant', 'idle_unanswered_continuation'):
            with self.subTest(reason=reason):
                retained = {'request_id': 'm', 'status': 'incomplete',
                    'native_status': 'idle', 'incomplete_reason': reason}
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                    current_result=retained, request_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = OSError('cannot observe resumed request')
                api.abort.return_value = True

                live.enforce_timeout(self.directory, api, 's')

                self.assertEqual(api.mock_calls, [mock.call.cancellation_snapshot('s', 'm'), mock.call.abort('s')])
                meta = live.read(self.directory)
                self.assertEqual(meta['current_result'], retained)
                self.assertIsNone(meta['request_cancellation'])

    def test_timeout_aborts_observed_resumed_work_after_provisional_idle(self):
        retained = {'request_id': 'm', 'status': 'incomplete',
            'native_status': 'idle', 'incomplete_reason': 'idle_unfinished_assistant'}
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
            current_result=retained)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        api.abort.return_value = True

        live.enforce_timeout(self.directory, api, 's')

        self.assertEqual(api.mock_calls, [mock.call.cancellation_snapshot('s', 'm'), mock.call.abort('s'),
                                         mock.call.cancellation_snapshot('s', 'm')])
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'],
            {'request_id': 'm', 'timeout_seconds': 2})

    def test_timeout_preserves_definitive_result_or_unexpired_provisional_idle(self):
        for status, reason, expired in (
                ('complete', None, True),
                ('incomplete', 'other_terminal_reason', True),
                ('incomplete', 'idle_unanswered_continuation', False)):
            with self.subTest(status=status, reason=reason, expired=expired):
                retained = {'request_id': 'm', 'status': status, 'incomplete_reason': reason}
                live.update(self.directory, timeout_seconds=60 if not expired else 2,
                    submitted_at=time.time() - (5 if expired else 0),
                    current_result=retained, request_cancellation=None)
                api = mock.Mock()

                live.enforce_timeout(self.directory, api, 's')

                self.assertEqual(api.mock_calls, [])
                meta = live.read(self.directory)
                self.assertEqual(meta['current_result'], retained)
                self.assertIsNone(meta['request_cancellation'])

    def test_timeout_rereads_request_after_control_lock(self):
        live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5)
        original_lock = live.locked
        @contextlib.contextmanager
        def replacing_lock(path, **kwargs):
            with original_lock(path, **kwargs):
                if path.name == 'control.lock':
                    live.update(self.directory, current_request_id='replacement', submitted_at=time.time())
                yield
        api = mock.Mock()
        with mock.patch.object(live, 'locked', side_effect=replacing_lock):
            live.enforce_timeout(self.directory, api, 's')
        api.abort.assert_not_called()

    def test_distinct_send_retains_previous_terminal_result(self):
        api = mock.Mock()
        api.snapshot.return_value = {'request_id': 'm', 'status': 'complete',
            'native_status': 'idle', 'text': 'final prior result'}
        api.stage.side_effect = ValueError('fixture stop after retention')
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'client', return_value=api):
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, 'fixture stop'):
                live.send(self.directory, 'new task', 'new')
        self.assertEqual((self.turn / 'result.txt').read_text(), 'final prior result')
        self.assertEqual(json.loads((self.turn / 'status.json').read_text())['status'], 'complete')

    def test_distinct_send_requires_durable_previous_timeout_projection(self):
        old = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial output'}
        live.remember(self.directory, old)
        expected = {**old, **live.batch.timeout_diagnostic(2)}
        meta = live.update(self.directory, current_result=expected,
                           request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
        path = self.turn / 'status.json'
        unrelated = self.directory / 'turn-unrelated'
        unrelated.mkdir()
        live.atomic(unrelated / 'status.json', {'request_id': 'other', 'status': 'complete'})
        api = mock.Mock()
        api.snapshot.return_value = old
        atomic = live.atomic

        def fail_projection(target, value):
            if target == path:
                raise OSError('status replace failed')
            return atomic(target, value)

        def stage(*args):
            self.assertEqual(json.loads(path.read_text()), expected)
            self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
            return 'next', {}

        api.stage.side_effect = stage
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with mock.patch.object(live, 'atomic', side_effect=fail_projection):
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, 'prior request m in turn-one.*no task was staged'):
                        live.send(self.directory, 'new task', 'new')
                    self.assertEqual(live.read(self.directory), meta)
                    self.assertEqual(json.loads(path.read_text()), old)
                    self.assertEqual((self.turn / 'result.txt').read_text(), old['text'])
            live.atomic(path, expected)
            with mock.patch.object(worker, 'sync_directory', side_effect=OSError('directory sync failed')) as sync:
                with self.assertRaisesRegex(ValueError, 'no task was staged.*directory sync failed'):
                    live.send(self.directory, 'new task', 'new')
                sync.assert_called_once_with(self.turn)
            api.snapshot.assert_not_called()
            api.stage.assert_not_called()
            self.assertEqual(live.read(self.directory), meta)
            self.assertEqual(live.send(self.directory, 'new task', 'new')['request_id'], 'next')

        self.assertEqual(json.loads(path.read_text()), expected)
        self.assertEqual(json.loads((unrelated / 'status.json').read_text()),
                         {'request_id': 'other', 'status': 'complete'})
        api.stage.assert_called_once()
        api.dispatch.assert_called_once_with('s', 'next', {})

    def test_distinct_send_rejects_unsettled_previous_timeout_after_stale_snapshot(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        retained = {'request_id': 'm', 'status': 'running', 'observed_boot_id': 'boot', 'observed_at_ns': 20}
        live.remember(self.directory, retained)
        live.update(self.directory, pending_timeout_cancellation=pending)
        api = mock.Mock()
        api.snapshot.return_value = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                                     'observed_boot_id': 'boot', 'observed_at_ns': 10}
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, r'unresolved timeout attribution.*no task was staged.*'
                                       r'Wait for a definitive result or explicitly cancel.*terminal and idle') as failure:
                live.send(self.directory, 'new task', 'new')
            self.assertIn('check and clear unresolved attribution', str(failure.exception))
        api.stage.assert_not_called()
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), retained)

    def test_distinct_send_explains_stopped_cancel_for_competing_abort_evidence(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        retained = {'request_id': 'm', 'session_id': 's', 'status': 'interrupted', 'native_status': 'idle'}
        live.update(self.directory, current_result=retained, pending_timeout_cancellation=pending,
                    manual_abort_uncertain='m')
        api = mock.Mock()
        api.snapshot.return_value = retained
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, r'Confirm backend shutdown or wait for idle reaping, '
                                       r'then run cancel on the stopped worker.*A live cancel does not clear'):
                live.send(self.directory, 'new task', 'new')
        api.stage.assert_not_called()
        api.dispatch.assert_not_called()
        self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)
        self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')

    def test_distinct_send_rejects_definitive_snapshot_that_lost_to_newer_active_result(self):
        retained = {'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                    'observed_boot_id': 'boot', 'observed_at_ns': 20, 'text': 'active'}
        live.remember(self.directory, retained)
        live.update(self.directory, request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
        api = mock.Mock()
        api.snapshot.return_value = {**retained, 'status': 'interrupted', 'native_status': 'idle', 'observed_at_ns': 10}
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, 'no authoritative terminal result; no task was staged'):
                live.send(self.directory, 'new task', 'new')
        api.stage.assert_not_called()
        api.dispatch.assert_not_called()
        self.assertEqual(live.read(self.directory)['current_result'], retained)

    def test_distinct_send_checks_newer_active_result_before_stage_and_at_cursor_publication(self):
        old = {'request_id': 'm', 'session_id': 's', 'status': 'incomplete', 'native_status': 'idle',
               'observed_at_ns': 10, 'observed_boot_id': 'boot', 'incomplete_reason': 'dispatched_without_execution'}
        active = {**old, 'status': 'running', 'native_status': 'busy', 'observed_at_ns': 20}
        for window in ('before stage', 'during stage'):
            with self.subTest(window=window):
                live.update(self.directory, current_result=None)
                api = mock.Mock()

                def snapshot(*args):
                    if window == 'before stage':
                        live.remember(self.directory, active)
                    return old

                def stage(*args):
                    with live.locked(self.directory / 'metadata.lock', blocking=False):
                        self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
                    live.remember(self.directory, active)
                    return 'staged', {}

                api.snapshot.side_effect = snapshot
                api.stage.side_effect = stage
                with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
                      mock.patch.object(live, 'client', return_value=api)):
                    worker.credit_save(False, None)
                    refused = 'Newer native work was retained' if window == 'before stage' else 'native dispatch was not sent'
                    with self.assertRaisesRegex(ValueError, refused):
                        live.send(self.directory, 'distinct', window)
                    if window == 'during stage':
                        with self.assertRaisesRegex(ValueError, 'Uncertain native staging receipt'):
                            live.send(self.directory, 'another distinct', 'another')
                self.assertEqual(api.stage.call_count, int(window == 'during stage'))
                api.dispatch.assert_not_called()
                self.assertEqual(live.read(self.directory)['current_result'], active)
                self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
                self.assertEqual(live.read(self.directory)['latest_turn'], self.turn.name)
                staged = list(self.directory.glob('turn-*/receipt.json'))
                self.assertEqual(len(staged), int(window == 'during stage'))
                if staged:
                    receipt = json.loads(staged[0].read_text())
                    self.assertEqual(receipt['stage_status'], 'staged')
                    self.assertEqual(receipt['dispatch_status'], 'pending')
                    self.assertEqual(receipt['request_id'], 'staged')

    def test_distinct_send_reuses_durable_outcome_when_staging_changes_observation_markers(self):
        prior = {'session_id': 's', 'request_id': 'm', 'status': 'complete', 'native_status': 'idle',
                 'text': 'prior answer', 'current_user_request_observed': True, 'observed_boot_id': 'boot',
                 'observed_at_ns': 10}
        live.remember(self.directory, prior)
        refreshed = {**prior, 'observed_at_ns': 20}
        refreshed.pop('current_user_request_observed')
        api = mock.Mock()
        # The first check also compares terminal content when the native read lacks A's marker.
        api.snapshot.return_value = {**refreshed, 'observed_at_ns': 5}
        real_sync = worker.sync_directory
        stage_started = False
        synced_after_stage = False

        def stage(*args):
            nonlocal stage_started
            live.remember(self.directory, refreshed)
            stage_started = True
            return 'next', {}

        def sync(path):
            nonlocal synced_after_stage
            real_sync(path)
            if stage_started and path == self.turn:
                synced_after_stage = True

        api.stage.side_effect = stage
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(worker, 'sync_directory', side_effect=sync)):
            worker.credit_save(False, None)
            self.assertEqual(live.send(self.directory, 'distinct', 'new')['request_id'], 'next')
        api.dispatch.assert_called_once_with('s', 'next', {})
        self.assertTrue(synced_after_stage)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), refreshed)

    def test_explicit_same_submission_recovers_exact_staged_task_and_consumes_proof_before_dispatch(self):
        from argparse import Namespace
        task = 'distinct'
        prior = {'session_id': 's', 'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                 'incomplete_reason': 'idle_unfinished_assistant', 'text': 'prior answer',
                 'observed_boot_id': 'boot', 'observed_at_ns': 10}
        active = {**prior, 'status': 'running', 'native_status': 'busy', 'observed_at_ns': 20}
        payload = {'agent': 'worker', 'variant': 'high', 'model': {'providerID': 'openai', 'modelID': 'gpt-6-luna'},
                   'parts': [{'type': 'text', 'id': 'native-part', 'text': task,
                              'metadata': {transport.REQUEST_MARKER: 'staged'}}]}
        api = mock.Mock()
        api.snapshot.return_value = prior
        live.update(self.directory, settings_sha256='initial-settings')

        def stage(*args):
            api.dispatch.assert_not_called()
            self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
            self.assertEqual(list(self.directory.glob('turn-*/receipt.json')), [])
            live.remember(self.directory, active)
            return 'staged', payload

        api.stage.side_effect = stage
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'configure_idle') as configure):
            worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, 'native dispatch was not sent'):
                live.send(self.directory, task, 'key')
            path, = self.directory.glob('turn-*/receipt.json')
            receipt = json.loads(path.read_text())
            self.assertIs(receipt['dispatch_prepared_locally'], True)
            self.assertEqual(receipt['staged_dispatch']['payload'], payload)
            self.assertEqual(live.read(self.directory)['current_result'], active)
            api.dispatch.assert_not_called()

            with self.assertRaisesRegex(ValueError, 'Uncertain native staging receipt'):
                live.send(self.directory, task, 'other', controls=Namespace(timeout=6))
            with self.assertRaisesRegex(ValueError, 'different task'):
                live.send(self.directory, 'changed task', 'key')
            with self.assertRaisesRegex(ValueError, 'omit control overrides'):
                live.send(self.directory, task, 'key', controls=Namespace(timeout=6))
            legacy = {key: value for key, value in receipt.items() if key != 'dispatch_prepared_locally'}
            live.atomic(path, legacy)
            with self.assertRaisesRegex(ValueError, 'uncertain native dispatch'):
                live.send(self.directory, task, 'key')
            live.atomic(path, receipt)
            configure.assert_not_called()
            self.assertEqual(live.read(self.directory)['settings_sha256'], 'initial-settings')

            live.update(self.directory, settings_sha256='changed-settings')
            with self.assertRaisesRegex(ValueError, 'Staged retry proof does not match'):
                live.send(self.directory, task, 'key')
            live.update(self.directory, settings_sha256='initial-settings')
            malformed = {**receipt['staged_dispatch'], 'payload': {**payload, 'noReply': True}}
            live.atomic(path, {**receipt, 'staged_dispatch': malformed})
            with self.assertRaisesRegex(ValueError, 'Staged retry proof does not match'):
                live.send(self.directory, task, 'key')
            live.atomic(path, receipt)

            api.snapshot.return_value = active
            with self.assertRaisesRegex(ValueError, 'Prior request is still active'):
                live.send(self.directory, task, 'key')
            api.cancellation_snapshot.assert_not_called()
            complete = {**prior, 'status': 'complete', 'observed_at_ns': 30}
            complete.pop('incomplete_reason')
            api.snapshot.return_value = complete
            late_prior = prior

            def read_native(session, request):
                with live.locked(self.directory / 'metadata.lock', blocking=False):
                    pass
                self.assertEqual((session, request), ('s', 'm'))
                return late_prior

            api.cancellation_snapshot.side_effect = read_native
            api.message_absent.return_value = True
            with self.assertRaisesRegex(ValueError, 'Prior request changed during staging; native dispatch was not sent'):
                live.send(self.directory, task, 'key')
            api.message_absent.assert_called_once_with('s', 'staged')
            api.dispatch.assert_not_called()
            self.assertEqual(json.loads(path.read_text()), receipt)
            self.assertEqual(live.read(self.directory)['current_result'], complete)
            late_prior = complete
            api.message_absent.return_value = False
            with self.assertRaisesRegex(ValueError, 'prepared message is absent'):
                live.send(self.directory, task, 'key')
            self.assertEqual(json.loads(path.read_text()), receipt)
            self.assertEqual(live.read(self.directory)['current_request_id'], 'm')

            api.message_absent.return_value = True
            sync = worker.sync_directory

            def fail_retry_sync(p):
                if p == path.parent:
                    raise OSError('staged proof sync failed')
                sync(p)

            api.cancellation_snapshot.reset_mock()
            api.message_absent.reset_mock()
            with (mock.patch.object(worker, 'sync_directory', side_effect=fail_retry_sync),
                  self.assertRaisesRegex(OSError, 'staged proof sync failed')):
                live.send(self.directory, task, 'key')
            api.cancellation_snapshot.assert_not_called()
            api.message_absent.assert_not_called()
            self.assertEqual(json.loads(path.read_text()), receipt)
            api.dispatch.assert_not_called()

            def absence_during_race(session, request):
                live.update(self.directory, current_result={**complete, 'text': 'other definitive result'})
                return True

            api.message_absent.side_effect = absence_during_race
            with self.assertRaisesRegex(ValueError, 'native dispatch was not sent'):
                live.send(self.directory, task, 'key')
            self.assertEqual(json.loads(path.read_text()), receipt)
            api.dispatch.assert_not_called()
            live.update(self.directory, current_result=complete)

            def dispatch(*args):
                saved = json.loads(path.read_text())
                self.assertEqual(saved['dispatch_status'], 'pending')
                self.assertIs(saved['dispatch_prepared_locally'], True)
                self.assertNotIn('staged_dispatch', saved)
                self.assertEqual(live.read(self.directory)['pending_dispatch'], path.parent.name)

            api.dispatch.side_effect = dispatch
            api.message_absent.side_effect = None
            api.cancellation_snapshot.reset_mock()
            api.message_absent.reset_mock()
            self.assertEqual(live.send(self.directory, task, 'key')['request_id'], 'staged')
            api.cancellation_snapshot.assert_called_once_with('s', 'm')
            api.message_absent.assert_called_once_with('s', 'staged')
            final_reads = [call for call in api.mock_calls if call[0] in {'message_absent', 'cancellation_snapshot'}]
            self.assertEqual(final_reads[-2:], [mock.call.message_absent('s', 'staged'),
                                                mock.call.cancellation_snapshot('s', 'm')])
            duplicate = live.send(self.directory, task, 'key')
            self.assertTrue(duplicate['already_submitted'])
            self.assertNotIn('staged_dispatch', duplicate)
        api.stage.assert_called_once()
        api.dispatch.assert_called_once_with('s', 'staged', payload)

    def test_failed_local_preparation_does_not_create_native_staging_uncertainty(self):
        prior = {'session_id': 's', 'request_id': 'm', 'status': 'complete', 'native_status': 'idle'}
        api = mock.Mock()
        api.snapshot.return_value = prior
        api.stage.side_effect = [OSError('local preparation failed'), ('next', {})]
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            worker.credit_save(False, None)
            with self.assertRaisesRegex(OSError, 'local preparation failed'):
                live.send(self.directory, 'distinct', 'key')
            self.assertIsNone(live.read(self.directory).get('pending_submission'))
            self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
            self.assertEqual(list(self.directory.glob('turn-*/receipt.json')), [])
            api.dispatch.assert_not_called()
            self.assertEqual(live.send(self.directory, 'distinct', 'key')['request_id'], 'next')
        api.dispatch.assert_called_once_with('s', 'next', {})

    def test_staged_request_does_not_inherit_prior_direct_assistant_result(self):
        messages = [
            {'info': {'id': '01', 'role': 'user'}, 'parts': []},
            {'info': {'id': '02', 'role': 'user'}, 'parts': []},
            {'info': {'id': '03', 'role': 'assistant', 'parentID': '01'},
             'parts': [{'type': 'text', 'text': 'earlier output finished after staging'}]},
        ]
        self.assertEqual(transport.request_assistants(messages, '02'), [])

    def test_consuming_ready_receipt_failure_leaves_existing_no_replay_fence(self):
        prior = {'session_id': 's', 'request_id': 'm', 'status': 'complete', 'native_status': 'idle', 'text': 'prior'}
        api = mock.Mock()
        api.snapshot.return_value = prior
        api.stage.return_value = ('next', {})
        fsync = os.fsync
        ready_paths = set()
        failed_paths = []

        def fail_consume_directory_sync(fd):
            directory = Path(os.readlink(f'/proc/self/fd/{fd}'))
            receipt_path = directory / 'receipt.json'
            if directory.parent == self.directory and directory.name.startswith('turn-') and receipt_path.is_file():
                saved = json.loads(receipt_path.read_text())
                if saved.get('stage_status') == 'staged':
                    if 'staged_dispatch' in saved:
                        fsync(fd)
                        ready_paths.add(directory)
                        return
                    self.assertIn(directory, ready_paths)
                    failed_paths.append(directory)
                    raise OSError('consumed receipt visible before turn directory sync')
            return fsync(fd)

        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api)):
            worker.credit_save(False, None)
            with (mock.patch.object(worker.os, 'fsync', side_effect=fail_consume_directory_sync),
                  self.assertRaisesRegex(OSError, 'visible before turn directory sync')):
                live.send(self.directory, 'distinct', 'key')
            self.assertEqual(len(failed_paths), 1)
            adopted = live.read(self.directory)
            self.assertEqual(adopted['current_request_id'], 'next')
            self.assertEqual(adopted['latest_turn'], failed_paths[0].name)
            self.assertEqual(adopted['pending_dispatch'], failed_paths[0].name)
            fenced = json.loads((failed_paths[0] / 'receipt.json').read_text())
            self.assertEqual(fenced['dispatch_status'], 'pending')
            self.assertIs(fenced['dispatch_prepared_locally'], True)
            self.assertNotIn('staged_dispatch', fenced)
            with mock.patch.object(live, 'status'):
                for key in ('key', 'other-key'):
                    with self.assertRaisesRegex(ValueError, 'Uncertain native dispatch'):
                        live.send(self.directory, 'distinct', key)
        api.stage.assert_called_once()
        api.dispatch.assert_not_called()
    def test_controls_reject_starting_backend(self):
        from argparse import Namespace
        live.update(self.directory, server_lifecycle='starting')
        args = Namespace(max_steps=3)
        original_lock = live.locked
        with mock.patch.object(live, 'locked', wraps=original_lock) as lock:
            with self.assertRaisesRegex(ValueError, 'backend is starting'):
                live.configure_idle(self.directory, args)
        self.assertIn(mock.call(self.directory / 'launch.lock'), lock.call_args_list)
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'starting')

    def test_orphan_backend_is_rejected(self):
        api = mock.Mock()
        api.request.return_value = {'healthy': True}
        with mock.patch.object(live, 'client', return_value=api), self.assertRaisesRegex(ValueError, 'no live owner'):
            live.ensure_server(self.directory)

    def test_pending_receipt_without_metadata_blocks_distinct_task(self):
        live.atomic(self.turn / 'receipt.json', {'stage_status': 'pending', 'submission_id': 'old'})
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'client') as api:
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, 'staging receipt'):
                live.send(self.directory, 'new task', 'new')
            api.assert_not_called()

    def test_active_request_blocks_distinct_task(self):
        api = mock.Mock()
        api.snapshot.return_value = {'status': 'running', 'native_status': 'busy'}
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'client', return_value=api):
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaisesRegex(ValueError, 'still active'):
                live.send(self.directory, 'new task', 'new')
            api.stage.assert_not_called()

    def test_invalid_server_auth_is_rejected(self):
        for value in ('', 'short', 'a' * 42, 'a' * 43 + '\n'):
            (self.directory / 'server-auth').write_text(value)
            with self.assertRaises(ValueError): live.server_password(self.directory)
        (self.directory / 'server-auth').write_text('a' * 43)
        self.assertEqual(live.server_password(self.directory), 'a' * 43)

    def test_lock_wait_is_interruptible(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            with live.locked(self.directory / 'control.lock', stopping=stop):
                self.fail('entered after stop')

    def test_incomplete_json_protocol_becomes_connection_error(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = http.client.IncompleteRead(b'')
        with mock.patch.object(api, 'open', return_value=response):
            with self.assertRaises(ConnectionError): api.request('GET', '/test')
            with self.assertRaises(ConnectionError): api.messages_since('s', 'm')

    def test_empty_stream_uses_snapshot_and_reconnects_until_deadline(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        with mock.patch.object(api, 'events', side_effect=lambda: (x for x in ())), mock.patch.object(api, 'snapshot', return_value={'status': 'running'}):
            start = time.monotonic()
            result = api.wait('s', 'm', timeout=0.05)
            self.assertTrue(result['wait_timed_out'])
            self.assertLess(time.monotonic() - start, 0.3)

    def test_length_finish_is_provisional_while_busy(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        messages = [{'info': {'id': 'm', 'role': 'user'}, 'parts': []},
                    {'info': {'id': 'n', 'role': 'assistant', 'parentID': 'm', 'finish': 'length', 'time': {'completed': 1}}, 'parts': []}]
        with mock.patch.object(api, 'messages_since', return_value=messages), mock.patch.object(api, 'questions', return_value=[]), mock.patch.object(api, 'request', return_value={'s': {'type': 'busy'}}):
            self.assertEqual(api.snapshot('s', 'm')['status'], 'running')

    def test_persistently_idle_unfinished_assistant_needs_stable_grace(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        messages = [{'info': {'id': 'm', 'role': 'user'}, 'parts': []},
                    {'info': {'id': 'n', 'role': 'assistant', 'parentID': 'm'}, 'parts': []}]
        with mock.patch.object(api, 'messages_since', return_value=messages), mock.patch.object(api, 'questions', return_value=[]), mock.patch.object(api, 'request', return_value={}), mock.patch.object(transport.time, 'monotonic', return_value=0):
            self.assertEqual(api.snapshot('s', 'm')['status'], 'queued')
        with mock.patch.object(api, 'messages_since', return_value=messages), mock.patch.object(api, 'questions', return_value=[]), mock.patch.object(api, 'request', return_value={}), mock.patch.object(transport.time, 'monotonic', return_value=11):
            self.assertEqual(api.snapshot('s', 'm')['incomplete_reason'], 'idle_unfinished_assistant')

    def test_failed_bounded_snapshot_invalidates_only_its_idle_stability_clock(self):
        messages = [{'info': {'id': 'm', 'role': 'user'}, 'parts': []},
                    {'info': {'id': 'n', 'role': 'assistant', 'parentID': 'm'}, 'parts': []}]
        for failure in ('child failure', 'late response'):
            with self.subTest(failure=failure):
                api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
                neighbor = ('s', 'other')
                api.idle_unfinished[neighbor] = ('neighbor signature', 0)
                with (mock.patch.object(api, 'messages_since', return_value=messages),
                      mock.patch.object(api, 'questions', return_value=[]),
                      mock.patch.object(api, 'request', return_value={}),
                      mock.patch.object(transport, 'boot_id', return_value='boot'),
                      mock.patch.object(transport.time, 'monotonic', return_value=0)):
                    old = api.snapshot('s', 'm')
                    stale = api.idle_unfinished[('s', 'm')]
                    child = mock.MagicMock()
                    child.__enter__.return_value = child
                    child.poll.return_value = 0
                    child.returncode = int(failure == 'child failure')
                    child.communicate.return_value = (json.dumps({'idle': list(stale), 'result': old}).encode(), None)
                    with (mock.patch.object(transport.subprocess, 'Popen', return_value=child),
                          mock.patch.object(transport.time, 'monotonic', side_effect=[15, 15, 16]),
                          self.assertRaises(TimeoutError if failure == 'late response' else ConnectionError)):
                        api.cancellation_snapshot('s', 'm')
                    self.assertNotIn(('s', 'm'), api.idle_unfinished)
                    self.assertEqual(api.idle_unfinished[neighbor], ('neighbor signature', 0))
                    with mock.patch.object(transport.time, 'monotonic', return_value=20):
                        api.restore_idle_evidence('s', 'm', old)
                        self.assertNotIn(('s', 'm'), api.idle_unfinished)
                        fresh = api.snapshot('s', 'm')
                        self.assertEqual(fresh['status'], 'queued')
                        self.assertEqual(fresh['idle_unfinished_evidence']['since'], 20)
                    with mock.patch.object(transport.time, 'monotonic', return_value=31):
                        self.assertEqual(api.snapshot('s', 'm')['incomplete_reason'], 'idle_unfinished_assistant')
                    # A subsequent successful child observation can write back fresh evidence.
                    with mock.patch.object(api, '_cancellation_observation', return_value={'result': fresh, 'idle': ['fresh', 32]}):
                        self.assertEqual(api.cancellation_snapshot('s', 'm'), fresh)
                    self.assertEqual(api.idle_unfinished[('s', 'm')], ('fresh', 32))

    def test_bin_symlink_to_runtime_is_rejected(self):
        source = self.root / 'source'
        (source / 'runtime').mkdir(parents=True)
        prefix = self.root / 'prefix'
        prefix.mkdir()
        (prefix / 'bin').symlink_to(source / 'runtime')
        with mock.patch.object(install, 'SOURCE', source), self.assertRaisesRegex(ValueError, 'outside the source runtime'):
            install.install(prefix)
        self.assertEqual(list((source / 'runtime').iterdir()), [])

    def test_atomic_save_preserves_existing_file_on_write_failure(self):
        path = self.root / 'state.json'
        worker.save(path, {'old': True})
        with mock.patch.object(worker.os, 'fsync', side_effect=OSError('fixture')), self.assertRaises(OSError):
            worker.save(path, {'new': True})
        self.assertEqual(json.loads(path.read_text()), {'old': True})
        self.assertEqual(list(self.root.glob('.receipt-*')), [])

    def batch_args(self):
        import argparse
        task = self.root / 'task.txt'
        task.write_text('fixture')
        key = self.root / 'key'
        key.write_text('fixture')
        key.chmod(0o600)
        args = argparse.Namespace(action='run', model='openai/gpt-6-luna', reasoning='high',
            worktree=str(self.root / 'project'), task_file=str(task), allow_write=False,
            max_steps=None, max_output_tokens=None, timeout=None)
        return args, key

    def test_batch_launch_failure_finishes_receipt(self):
        args, key = self.batch_args()
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(worker, 'KEY', key), mock.patch.object(worker.subprocess, 'Popen', side_effect=OSError('fixture')):
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaises(OSError): worker.execute(args)
        records = [json.loads(p.read_text()) for p in self.root.glob('*/metadata.json')]
        failed = next(record for record in records if record.get('failure_reason') == 'native_launch_failed')
        self.assertEqual(failed['status'], 'failed')
        self.assertTrue((self.root / failed['run_id'] / failed['latest_turn'] / 'result.txt').exists())

    def test_batch_sigterm_stops_child_and_records_interruption(self):
        import signal
        args, key = self.batch_args()
        process = mock.Mock(pid=999999, returncode=None)
        process.wait.side_effect = lambda **kwargs: setattr(process, 'returncode', -15)
        process.communicate.side_effect = lambda *a, **k: signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(worker, 'KEY', key), mock.patch.object(worker.subprocess, 'Popen', return_value=process), mock.patch.object(worker.os, 'killpg') as kill, contextlib.redirect_stdout(__import__('io').StringIO()):
            with worker.credit_lock(): worker.credit_save(False, None)
            self.assertEqual(worker.execute(args), 124)
            kill.assert_called_once_with(process.pid, signal.SIGTERM)
            process.wait.assert_called_once()

    def test_dependencies_are_prepared_offline_and_reusable_with_or_without_hook(self):
        hook = (worker.ROOT / 'command_environment.js').as_uri()
        for name, settings in (('default', {'plugin': []}), ('local-hook', {'plugin': [hook]})):
            with self.subTest(name=name):
                directory = self.directory / name
                directory.mkdir(mode=0o700)
                with mock.patch.object(worker.subprocess, 'Popen', side_effect=AssertionError('No package install at startup')):
                    first = worker.environment(directory, settings)
                    second = worker.environment(directory, settings)
                config = Path(first['XDG_CONFIG_HOME']) / 'opencode'
                modules = config / 'node_modules'
                self.assertEqual(first, second)
                self.assertEqual(json.loads(first['OPENCODE_CONFIG_CONTENT']), settings)
                self.assertTrue(modules.is_symlink())
                self.assertEqual(modules.resolve(), (worker.ROOT / 'runtime/node_modules').resolve())
                manifest = json.loads((config / 'package.json').read_text())
                lock = json.loads((config / 'package-lock.json').read_text())
                self.assertEqual(manifest['dependencies']['@opencode-ai/plugin'], worker.VERSION)
                self.assertEqual(lock['packages']['']['dependencies'], manifest['dependencies'])
                self.assertNotIn('HTTPS_PROXY', first)

    def test_missing_or_mismatched_dependency_fails_without_hook(self):
        with mock.patch.object(worker, 'ROOT', self.root):
            with self.assertRaisesRegex(ValueError, 'npm ci --prefix runtime'):
                worker.environment(self.directory, {'plugin': []})
            plugin = self.root / 'runtime/node_modules/@opencode-ai/plugin/package.json'
            plugin.parent.mkdir(parents=True)
            plugin.write_text(json.dumps({'version': '0.0.0'}))
            with self.assertRaisesRegex(ValueError, 'npm ci --prefix runtime'):
                worker.environment(self.directory, {'plugin': []})

    def test_dependency_link_guard_applies_to_active_config(self):
        settings = {'plugin': []}
        env = worker.environment(self.directory, settings)
        modules = Path(env['XDG_CONFIG_HOME']) / 'opencode/node_modules'
        self.assertTrue(modules.is_symlink())
        modules.unlink()
        modules.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Unexpected plugin dependency link'):
            worker.environment(self.directory, settings)

    def test_new_runtime_prefix_uses_its_own_config_and_retains_native_paths(self):
        home = self.directory / 'home'
        home.mkdir(mode=0o700)
        legacy_modules = home / 'config/opencode/node_modules'
        (home / 'config').mkdir(mode=0o700)
        legacy_modules.parent.mkdir(mode=0o700)
        legacy_modules.mkdir(mode=0o700)
        marker = legacy_modules / 'retained-install'
        marker.write_text('retained')

        settings = {'plugin': []}
        first = worker.environment(self.directory, settings)
        first_modules = Path(first['XDG_CONFIG_HOME']) / 'opencode/node_modules'
        runtime = worker.ROOT / 'runtime'
        moved_runtime = self.root / 'other-prefix/runtime'
        for name in ('package.json', 'package-lock.json', 'node_modules/@opencode-ai/plugin/package.json'):
            target = moved_runtime / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((runtime / name).read_text())
        with mock.patch.object(worker, 'ROOT', moved_runtime.parent):
            moved = worker.environment(self.directory, settings)

        self.assertNotEqual(first['XDG_CONFIG_HOME'], moved['XDG_CONFIG_HOME'])
        moved_modules = Path(moved['XDG_CONFIG_HOME']) / 'opencode/node_modules'
        self.assertTrue(moved_modules.is_symlink())
        self.assertEqual(moved_modules.resolve(), moved_runtime / 'node_modules')
        self.assertTrue(first_modules.is_symlink())
        self.assertEqual(first_modules.resolve(), (runtime / 'node_modules').resolve())
        self.assertFalse(legacy_modules.is_symlink())
        self.assertEqual(marker.read_text(), 'retained')
        for key in ('HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CACHE_HOME'):
            self.assertEqual(first[key], moved[key])

    def test_shutdown_starting_is_not_reported_stopped(self):
        live.update(self.directory, server_lifecycle='starting')
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'client') as api:
            with self.assertRaisesRegex(ValueError, 'Backend is starting'):
                live.main(['shutdown', self.directory.name])
        api.assert_not_called()
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'starting')

    def test_cancel_starting_is_not_reported_requested(self):
        live.update(self.directory, server_lifecycle='starting')
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'client') as api:
            with self.assertRaisesRegex(ValueError, 'Backend is starting; retry cancel'):
                live.main(['cancel', self.directory.name])
        api.assert_not_called()
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'starting')

    def test_quiet_owner_ticks_keep_one_subscription(self):
        release = threading.Event()
        stopping = threading.Event()
        api = mock.Mock()
        def events(**kwargs):
            yield {'type': 'server.connected'}
            release.wait()
            yield {'type': 'session.idle'}
        api.events.side_effect = events
        stream = live.owner_events(api, stopping, interval=0.01)
        try:
            self.assertEqual(next(stream)['type'], 'server.connected')
            for _ in range(3):
                self.assertEqual(next(stream)['type'], 'observer.tick')
            release.set()
            # Releasing the reader does not order it ahead of the next reconciliation tick.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                event = next(stream)
                if event['type'] == 'session.idle':
                    break
                self.assertEqual(event['type'], 'observer.tick')
            else:
                self.fail('The released event never reached the same subscription')
            api.events.assert_called_once_with(timeout=15)
        finally:
            release.set()
            stream.close()

    def test_shutdown_publishes_intent_before_abort(self):
        live.remember(self.directory, {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'})
        api = mock.Mock()
        api.abort.side_effect = lambda session: self.assertTrue(live.read(self.directory)['stop_requested'])
        api.cancellation_snapshot.side_effect = OSError('final snapshot unavailable')
        api.cancellation_status.return_value = 'idle'
        api.cancellation_shutdown_idle.return_value = True
        def stopped(*args):
            self.publish_stopped_while_signalling()
            return True
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'signal_owned', side_effect=stopped) as signal_owned,
              contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
            api.abort.assert_called_once_with('s')
            api.cancellation_status.assert_called_once_with('s', deadline=mock.ANY)
            api.cancellation_shutdown_idle.assert_called_once_with('s', deadline=mock.ANY)
            signal_owned.assert_called_once()
            self.assertEqual(json.loads(output.getvalue())['status'], 'stopped')
            self.assertIn('final snapshot unavailable', errors.getvalue())

    def test_explicit_abort_continues_when_pre_and_post_abort_result_text_cannot_be_retained(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'text': 'partial output', 'error': {'name': 'MessageAbortedError'}}
        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        atomic = live.atomic
        for action in ('cancel', 'shutdown'):
            with self.subTest(action=action):
                live.update(self.directory, current_result=None, request_cancellation=None,
                            pending_timeout_cancellation=pending, server_lifecycle='running', stop_requested=False)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = interrupted
                api.cancellation_status.return_value = 'idle'

                def abort(session):
                    meta = live.read(self.directory)
                    self.assertIsNone(meta.get('pending_timeout_cancellation'))
                    self.assertEqual(meta['request_cancellation'], pending)
                    self.assertEqual(meta['current_result'], expected)
                    return True

                def stopped(*args):
                    self.publish_stopped_while_signalling()
                    return True

                api.abort.side_effect = abort

                def fail_status(path, value):
                    if path == self.turn / 'status.json':
                        self.assertEqual(live.read(self.directory)['current_result'], expected)
                        raise OSError('status.json write failed')
                    return atomic(path, value)

                with (mock.patch.object(worker, 'STATE', self.root),
                      mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'atomic', side_effect=fail_status),
                      mock.patch.object(worker, 'durable_text', side_effect=OSError('result.txt write failed')),
                      mock.patch.object(live, 'signal_owned', side_effect=stopped) as signal_owned,
                      contextlib.redirect_stdout(io.StringIO()) as output,
                      contextlib.redirect_stderr(io.StringIO()) as errors):
                    self.assertEqual(live.main([action, self.directory.name]), 0)

                api.abort.assert_called_once_with('s')
                self.assertEqual(signal_owned.call_count, 1 if action == 'shutdown' else 0)
                self.assertEqual(json.loads(output.getvalue())['status'],
                                 'stopped' if action == 'shutdown' else 'cancel_requested')
                self.assertIn('result.txt write failed', errors.getvalue())
                self.assertIn('status.json write failed', errors.getvalue())
                self.assertEqual(live.read(self.directory)['current_result'], expected)

    def test_manual_abort_rolls_back_visible_marker_if_prepare_failed(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, pending_timeout_cancellation=pending)
        (self.directory / live.TIMEOUT_RECEIPT_LOCK).touch()
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        api.abort.return_value = False
        atomic = live.atomic

        def fail_after_replace(path, value):
            atomic(path, value)
            if path == self.directory / 'metadata.json' and value.get('manual_abort_uncertain') == 'm':
                raise OSError('directory sync failed after visible replace')

        with live.locked(self.directory / 'control.lock'):
            with (mock.patch.object(live, 'atomic', side_effect=fail_after_replace),
                  self.assertRaisesRegex(ValueError, 'native abort was not sent')):
                live.cancel_request(self.directory, api, 's', live.read(self.directory))
            self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)
            self.assertIsNone(live.read(self.directory).get('manual_abort_uncertain'))
            # An already-present marker must be synced and never rolled back by a later attempt.
            live.update(self.directory, manual_abort_uncertain='m')
            with (mock.patch.object(worker, 'sync_directory', side_effect=OSError('directory sync still unavailable')),
                  self.assertRaisesRegex(ValueError, 'native abort was not sent')):
                live.cancel_request(self.directory, api, 's', live.read(self.directory))
            self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')
            self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)
            api.abort.assert_not_called()
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        api.abort.assert_called_once_with('s')

    def test_refused_manual_abort_preserves_deadline_evidence_even_with_racing_observer(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'session_id': 's', 'request_id': 'm', 'status': 'interrupted',
                       'native_status': 'idle', 'text': 'partial'}
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                live.update(self.directory, pending_timeout_cancellation=pending, current_result=None,
                            manual_abort_uncertain=None, request_cancellation=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = TimeoutError('pre-observation unavailable')
                error = URLError(ConnectionResetError('lost reply') if ambiguous
                                 else ConnectionRefusedError('connection refused'))

                def abort(session):
                    live.remember(self.directory, interrupted)
                    meta = live.read(self.directory)
                    self.assertEqual(meta['pending_timeout_cancellation'], pending)
                    self.assertNotIn('reason', meta['current_result'])
                    raise error

                api.abort.side_effect = abort
                with (live.locked(self.directory / 'control.lock'), contextlib.redirect_stderr(io.StringIO()),
                      self.assertRaises(URLError) as raised):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                self.assertIs(raised.exception, error)
                meta = live.read(self.directory)
                self.assertEqual(meta['manual_abort_uncertain'], 'm' if ambiguous else None)
                self.assertEqual(meta['pending_timeout_cancellation'], pending if ambiguous else None)
                self.assertEqual(meta['request_cancellation'], None if ambiguous else pending)
                self.assertEqual(meta['current_result'].get('reason'), None if ambiguous else 'timeout')
                api.abort.assert_called_once_with('s')

    def test_transmitted_manual_abort_does_not_relabel_concurrent_interruption(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        active = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        interrupted = {**active, 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial'}
        live.update(self.directory, current_result=None, pending_timeout_cancellation=pending)
        api = mock.Mock()
        api.abort.return_value = True

        def snapshot(session, request_id):
            if api.abort.called:
                # The earlier running read returns after another observer retained interruption.
                live.remember(self.directory, interrupted)
            return active

        api.cancellation_snapshot.side_effect = snapshot
        with live.locked(self.directory / 'control.lock'):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        latest = live.read(self.directory)
        self.assertIsNone(latest.get('request_cancellation'))
        self.assertEqual(latest['pending_timeout_cancellation'], pending)
        self.assertEqual(latest['manual_abort_uncertain'], 'm')
        self.assertEqual(latest['current_result'], interrupted)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), interrupted)
        api.abort.assert_called_once_with('s')

    def test_newer_interruption_keeps_competing_evidence_if_observer_settled_an_earlier_result_during_post(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        active = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy',
                  'observed_at_ns': 10, 'observed_boot_id': 'boot'}
        completed = {**active, 'status': 'complete', 'native_status': 'idle', 'observed_at_ns': 20}
        interrupted = {**completed, 'status': 'interrupted', 'observed_at_ns': 30, 'text': 'newer partial'}
        live.update(self.directory, current_result=active, pending_timeout_cancellation=pending)
        api = mock.Mock()
        api.cancellation_snapshot.side_effect = [active, interrupted]

        def abort(session):
            live.remember(self.directory, completed)
            self.assertIsNone(live.read(self.directory).get('pending_timeout_cancellation'))
            return True

        api.abort.side_effect = abort
        with live.locked(self.directory / 'control.lock'):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        latest = live.read(self.directory)
        self.assertEqual(latest['current_result'], interrupted)
        self.assertEqual(latest['pending_timeout_cancellation'], pending)
        self.assertEqual(latest['manual_abort_uncertain'], 'm')
        self.assertIsNone(latest.get('request_cancellation'))

    def test_failed_prepare_rollback_preserves_ambiguity_if_both_replaces_are_visible(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, pending_timeout_cancellation=pending)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'queued'}
        atomic = live.atomic
        writes = []

        def do_not_sync_first_two_writes(path, value):
            atomic(path, value)
            writes.append(value.get('manual_abort_uncertain'))
            if len(writes) <= 2:
                raise OSError('directory sync unavailable after replace')

        with (live.locked(self.directory / 'control.lock'),
              mock.patch.object(live, 'atomic', side_effect=do_not_sync_first_two_writes),
              self.assertRaisesRegex(ValueError, 'native abort was not sent.*unable to durably roll back')):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        self.assertEqual(writes, ['m', None, 'm'])
        api.abort.assert_not_called()
        meta = live.read(self.directory)
        self.assertEqual(meta['manual_abort_uncertain'], 'm')
        self.assertEqual(meta['pending_timeout_cancellation'], pending)

    def test_never_timed_manual_abort_does_not_require_metadata_directory_sync(self):
        api = mock.Mock()
        api.abort.return_value = False
        with (live.locked(self.directory / 'control.lock'),
              mock.patch.object(worker, 'sync_directory', side_effect=OSError('directory sync unavailable')) as sync):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        sync.assert_not_called()
        api.abort.assert_called_once_with('s')
        self.assertIsNone(live.read(self.directory).get('manual_abort_uncertain'))

    def test_manual_abort_needs_metadata_lock_only_for_exact_timeout_history(self):
        lock = live.locked
        active = {'session_id': 's', 'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        for timed in (False, True):
            with self.subTest(timed=timed):
                saved = live.update(self.directory, pending_timeout_cancellation=None)
                if timed:
                    saved = {**saved, 'pending_timeout_cancellation': {'request_id': 'm', 'timeout_seconds': 2}}
                api = mock.Mock()
                api.abort.return_value = True
                api.cancellation_snapshot.return_value = active

                def unavailable_metadata(path, **kwargs):
                    return lock(path, blocking=False) if path.name == 'metadata.lock' else lock(path, **kwargs)

                with lock(self.directory / 'control.lock'), lock(self.directory / 'metadata.lock'), \
                        mock.patch.object(live, 'locked', side_effect=unavailable_metadata):
                    if timed:
                        with self.assertRaisesRegex(ValueError, 'native abort was not sent'):
                            live.cancel_request(self.directory, api, 's', saved)
                    else:
                        live.cancel_request(self.directory, api, 's', saved)
                self.assertEqual(api.abort.call_count, int(not timed))

    def test_untimed_followup_abort_ignores_retired_timeout_claim_inode(self):
        retry = live.TimeoutReceiptRetry(self.directory)
        live.update(self.directory, timeout_seconds=2)
        retry.prepare()
        next_turn = self.directory / 'turn-next'
        next_turn.mkdir()
        live.update(self.directory, current_request_id='next', latest_turn=next_turn.name, timeout_seconds=None,
                    request_cancellation={'request_id': 'm', 'timeout_seconds': 2})
        api = mock.Mock()
        api.abort.return_value = False
        with (live.locked(self.directory / 'control.lock'),
              mock.patch.object(worker, 'sync_directory', side_effect=OSError('irrelevant sync failed')) as sync):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        sync.assert_not_called()
        api.abort.assert_called_once_with('s')
        self.assertTrue(retry.path.exists())
        self.assertIsNone(live.read(self.directory).get('manual_abort_uncertain'))

    def test_ambiguous_manual_abort_never_becomes_a_later_timeout(self):
        busy = {'request_id': 'm', 'status': 'running', 'native_status': 'busy'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        atomic = live.atomic
        for post in (OSError('post-abort snapshot unavailable'), {**busy, 'request_id': 'other'}, interrupted):
            with self.subTest(post=post):
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            manual_abort_uncertain=None, request_cancellation=None, current_result=None)
                api = mock.Mock()
                api.cancellation_snapshot.side_effect = [post, busy, busy]

                def abort(session):
                    self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')
                    return True

                def fail_confirmation(path, value):
                    if path.name == 'metadata.json' and value.get('request_cancellation'):
                        raise OSError('manual confirmation not durable')
                    return atomic(path, value)

                api.abort.side_effect = abort
                with (live.locked(self.directory / 'control.lock'), contextlib.redirect_stderr(io.StringIO()),
                      mock.patch.object(live, 'atomic', side_effect=fail_confirmation)):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')
                live.enforce_timeout(self.directory, api, 's')
                self.assertEqual(api.abort.call_count, 3)
                self.assertIsNone(live.read(self.directory)['request_cancellation'])
                live.remember(self.directory, interrupted)
                self.assertNotIn('reason', live.read(self.directory)['current_result'])
                self.assertIsNone(live.read(self.directory).get('request_cancellation'))

    def test_first_manual_abort_with_exact_nonterminal_result_clears_own_uncertainty(self):
        live.update(self.directory, timeout_seconds=2)
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'queued', 'native_status': 'idle'}
        with live.locked(self.directory / 'control.lock'):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        self.assertIsNone(live.read(self.directory)['manual_abort_uncertain'])
        self.assertIsNone(live.read(self.directory).get('request_cancellation'))

    def test_manual_abort_grace_only_idle_clears_own_marker_on_confirmed_cursor(self):
        grace = {'session_id': 's', 'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                 'incomplete_reason': 'dispatched_without_execution', 'execution_observed': False, 'questions': []}
        for label, change in (
                ('confirmed', {}), ('earlier marker', {}), ('unconfirmed', {}),
                ('execution', {'execution_observed': True}), ('pending question', {'questions': ['input']}),
                ('other reason', {'incomplete_reason': 'idle_unfinished_assistant'}),
                ('wrong session', {'session_id': 'other'}), ('error', {'error': {'name': 'NativeError'}})):
            with self.subTest(label=label):
                live.update(self.directory, timeout_seconds=2, submitted_at=time.time() - 5,
                            manual_abort_uncertain='m' if label == 'earlier marker' else None,
                            pending_dispatch=self.turn.name if label == 'unconfirmed' else None)
                api = mock.Mock()
                api.abort.return_value = True
                api.cancellation_snapshot.return_value = {**grace, **change}
                with live.locked(self.directory / 'control.lock'):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                self.assertEqual(live.read(self.directory)['manual_abort_uncertain'],
                                 None if label == 'confirmed' else 'm')
                api.abort.assert_called_once_with('s')
                if label == 'confirmed':
                    api.cancellation_snapshot.return_value = {**grace, 'status': 'running', 'native_status': 'busy',
                                                             'execution_observed': True}
                    live.enforce_timeout(self.directory, api, 's')
                    live.remember(self.directory, {**grace, 'status': 'interrupted', 'text': 'partial'})
                    self.assertEqual(api.abort.call_count, 2)
                    self.assertEqual(live.read(self.directory)['current_result']['reason'], 'timeout')
                    live.update(self.directory, request_cancellation=None, current_result=None)

    def test_manual_abort_refusal_clears_only_uncertainty_created_for_its_own_attempt(self):
        refusal = ConnectionRefusedError('connect refused')
        for error, prior, expected in (
                (refusal, None, None),
                (URLError(refusal), None, None),
                (refusal, 'm', 'm'),
                (URLError(ConnectionResetError('lost reply')), None, 'm'),
                (TimeoutError('lost reply'), None, 'm')):
            with self.subTest(error=error, prior=prior):
                live.update(self.directory, timeout_seconds=2, manual_abort_uncertain=prior)
                api = mock.Mock()
                api.abort.side_effect = error
                with live.locked(self.directory / 'control.lock'), self.assertRaises(OSError) as raised:
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                self.assertIs(raised.exception, error)
                self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], expected)
                api.abort.assert_called_once_with('s')
                api.cancellation_snapshot.assert_not_called()

    def test_manual_abort_refusal_keeps_uncertainty_if_clear_was_not_durable(self):
        live.update(self.directory, timeout_seconds=2)
        api = mock.Mock()
        refusal = ConnectionRefusedError('connect refused')
        api.abort.side_effect = refusal
        atomic = live.atomic

        def fail_after_clear(path, meta):
            atomic(path, meta)
            if not meta.get('manual_abort_uncertain'):
                raise OSError('clear directory sync failed')

        with (live.locked(self.directory / 'control.lock'),
              mock.patch.object(live, 'atomic', side_effect=fail_after_clear),
              contextlib.redirect_stderr(io.StringIO()) as stderr,
              self.assertRaises(ConnectionRefusedError) as raised):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))
        self.assertIs(raised.exception, refusal)
        self.assertIn('clear directory sync failed', stderr.getvalue())
        self.assertEqual(live.read(self.directory)['manual_abort_uncertain'], 'm')

    def test_manual_abort_does_not_clear_observed_timeout_when_authoritative_retention_fails(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        prior = {'request_id': 'm', 'status': 'running'}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                       'text': 'partial', 'error': {'name': 'MessageAbortedError'}}
        expected = {**interrupted, **live.batch.timeout_diagnostic(2)}
        live.remember(self.directory, prior)
        live.update(self.directory, pending_timeout_cancellation=pending)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = interrupted
        atomic = live.atomic

        def fail_proven_retention(path, value):
            if path.name == 'metadata.json' and value.get('current_result') == expected:
                raise OSError('qualified interruption write failed')
            return atomic(path, value)

        def abort(session):
            self.assertEqual(live.read(self.directory)['current_result'], expected)
            return False

        api.abort.side_effect = abort
        with live.locked(self.directory / 'control.lock'):
            with (mock.patch.object(live, 'atomic', side_effect=fail_proven_retention),
                  self.assertRaisesRegex(ValueError, 'native abort was not sent: qualified interruption write failed')):
                live.cancel_request(self.directory, api, 's', live.read(self.directory))
            api.abort.assert_not_called()
            meta = live.read(self.directory)
            self.assertEqual(meta['current_result'], prior)
            self.assertEqual(meta['pending_timeout_cancellation'], pending)
            live.cancel_request(self.directory, api, 's', meta)

        self.assertEqual(live.read(self.directory)['request_cancellation'], pending)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), expected)
        self.assertEqual((self.turn / 'result.txt').read_text(), 'partial')
        api.abort.assert_called_once_with('s')
        self.assertEqual(api.cancellation_snapshot.call_args_list, [mock.call('s', 'm')] * 2)
        api.snapshot.assert_not_called()

    def test_distinct_send_requires_repair_of_explicit_interruption_text(self):
        api = mock.Mock()
        api.abort.return_value = True
        result = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle', 'text': 'partial output'}
        api.cancellation_snapshot.return_value = result
        api.snapshot.return_value = result
        api.stage.return_value = ('next', {})
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api), contextlib.redirect_stderr(io.StringIO())):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with mock.patch.object(worker, 'durable_text', side_effect=OSError('text projection failed')):
                with live.locked(self.directory / 'control.lock'):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                self.assertEqual(live.read(self.directory)['current_result'], result)
                with self.assertRaisesRegex(ValueError, 'Could not retain interrupted result.*no task was staged'):
                    live.send(self.directory, 'new task', 'new')
                api.stage.assert_not_called()
            with mock.patch.object(live, 'client', side_effect=OSError('native unavailable')):
                self.assertEqual(live.status(self.directory)['text'], result['text'])
            self.assertEqual((self.turn / 'result.txt').read_text(), result['text'])
            self.assertEqual(live.send(self.directory, 'new task', 'new')['request_id'], 'next')
        api.dispatch.assert_called_once_with('s', 'next', {})

    def test_distinct_send_requires_repair_of_retained_provisional_partial_text(self):
        partial = {'request_id': 'm', 'session_id': 's', 'status': 'incomplete', 'native_status': 'idle',
                   'incomplete_reason': 'idle_unfinished_assistant', 'text': 'orphan partial'}
        api = mock.Mock()
        api.snapshot.return_value = {**partial, 'text': ''}
        api.stage.return_value = ('next', {})
        with (mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'ensure_server'),
              mock.patch.object(live, 'client', return_value=api), contextlib.redirect_stderr(io.StringIO())):
            with worker.credit_lock():
                worker.credit_save(False, None)
            with mock.patch.object(worker, 'durable_text', side_effect=OSError('text projection failed')):
                with live.locked(self.directory / 'metadata.lock'):
                    live.retain_orphan_result(self.directory, live.read(self.directory), partial)
                self.assertEqual(live.read(self.directory)['current_result'], partial)
                with self.assertRaisesRegex(ValueError, 'Could not retain incomplete result.*no task was staged'):
                    live.send(self.directory, 'new task', 'new')
                api.stage.assert_not_called()
                api.snapshot.assert_not_called()
            self.assertEqual(live.send(self.directory, 'new task', 'new')['request_id'], 'next')
        api.dispatch.assert_called_once_with('s', 'next', {})
        self.assertEqual((self.turn / 'result.txt').read_text(), partial['text'])
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), partial)

    def test_explicit_abort_requires_durable_settlement_of_competing_timeout(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial output'}
        atomic = live.atomic
        for retained in (False, True):
            with self.subTest(retained=retained):
                if retained:
                    live.remember(self.directory, interrupted)
                live.update(self.directory, pending_timeout_cancellation=pending)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'running'}

                def fail_settlement(path, value):
                    if path == self.directory / 'metadata.json' and (
                            value.get('pending_timeout_cancellation') is None or value.get('manual_abort_uncertain')):
                        raise OSError('metadata sync failed')
                    return atomic(path, value)

                with (mock.patch.object(live, 'atomic', side_effect=fail_settlement),
                      live.locked(self.directory / 'control.lock'),
                      self.assertRaisesRegex(ValueError, 'native abort was not sent.*metadata sync failed')):
                    live.cancel_request(self.directory, api, 's', live.read(self.directory))
                api.abort.assert_not_called()
                self.assertEqual(live.read(self.directory)['pending_timeout_cancellation'], pending)

    def test_explicit_abort_reports_projection_failure_after_authoritative_settlement(self):
        interruption = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial output'}
        cancellation = {'request_id': 'm', 'timeout_seconds': 2}
        live.remember(self.directory, interruption)
        live.update(self.directory, pending_timeout_cancellation=cancellation)
        expected = {**interruption, **live.batch.timeout_diagnostic(2)}
        atomic = live.atomic
        api = mock.Mock()
        api.abort.return_value = False

        def fail_projection(path, result):
            if path == self.turn / 'status.json':
                self.assertEqual(live.read(self.directory)['current_result'], expected)
                raise OSError('status projection write failed')
            return atomic(path, result)

        with (mock.patch.object(live, 'atomic', side_effect=fail_projection),
              contextlib.redirect_stderr(io.StringIO()) as errors,
              live.locked(self.directory / 'control.lock')):
            live.cancel_request(self.directory, api, 's', live.read(self.directory))

        api.abort.assert_called_once_with('s')
        api.cancellation_snapshot.assert_not_called()
        self.assertIn('status projection write failed', errors.getvalue())
        self.assertEqual(live.read(self.directory)['request_cancellation'], cancellation)
        self.assertEqual(json.loads((self.turn / 'status.json').read_text()), interruption)

    def test_shutdown_reports_unverified_owned_backend_after_optional_receipt_failure(self):
        live.remember(self.directory, {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'})
        api = mock.Mock()
        api.abort.return_value = True
        api.cancellation_snapshot.side_effect = OSError('snapshot unavailable')
        api.cancellation_status.return_value = 'idle'
        api.cancellation_shutdown_idle.return_value = True
        with (mock.patch.object(worker, 'STATE', self.root),
              mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'signal_owned', return_value=False) as signal_owned,
              contextlib.redirect_stderr(io.StringIO()) as errors,
              self.assertRaisesRegex(ValueError, 'verified owned backend could not be signaled; shutdown not confirmed')):
            live.main(['shutdown', self.directory.name])
        self.assertEqual([call.args[1] for call in signal_owned.call_args_list], ['owner', 'native_server'])
        self.assertIn('snapshot unavailable', errors.getvalue())
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')

    def test_rollback_preserves_both_original_and_cleanup_errors(self):
        # The install's explicit cleanup diagnostic must retain the initiating failure.
        source = self.root / 'source'
        runtime = source / 'runtime'
        binary = runtime / 'node_modules/opencode-linux-x64/bin/opencode'
        binary.parent.mkdir(parents=True)
        binary.write_text('fixture')
        for name in (*install.MODULES, 'README.md', 'LICENSE'):
            (source / name).write_text('fixture')
        with mock.patch.object(install, 'SOURCE', source), mock.patch.object(install.shutil, 'copyfile', side_effect=OSError('original')), mock.patch.object(install, 'remove_tree', side_effect=OSError('cleanup')):
            with self.assertRaisesRegex(OSError, 'original; rollback also failed: cleanup'):
                install.install(self.root / 'prefix')


    def test_installer_rejects_external_bin_symlink_without_writes(self):
        prefix = self.root / 'prefix'
        prefix.mkdir()
        external = self.root / 'external'
        external.mkdir()
        (prefix / 'bin').symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'inside the installation prefix'):
            install.install(prefix)
        self.assertEqual(list(external.iterdir()), [])
        self.assertFalse((prefix / 'share').exists())

    def test_managed_start_accepts_both_long_context_forms(self):
        import io
        base = ['--task-file', 'fixture', '--worktree', '/tmp', '--model', 'gpt-6-luna', '--reasoning', 'high']
        for command in (['start'], ['run', '--live']):
            for flag, expected in (([], False), (['--long-context'], True), (['--no-long-context'], False)):
                with self.subTest(command=command, flag=flag), mock.patch.object(worker, 'STATE', self.root), mock.patch.object(live, 'start', return_value={'run_id': 'fixture'}) as start, mock.patch.object(live, 'wait', return_value={'status': 'complete'}), contextlib.redirect_stdout(io.StringIO()):
                    cli_router.main(command + base + flag)
                    self.assertIs(start.call_args.args[0].long_context, expected)
                    self.assertTrue((self.root / 'start.lock').is_file())

    def test_staged_unadopted_receipt_blocks_distinct_submission(self):
        orphan = self.directory / 'turn-orphan'
        orphan.mkdir()
        live.atomic(orphan / 'receipt.json', {'request_id': 'orphan', 'submission_id': 'old',
            'task_sha256': 'old', 'stage_status': 'staged', 'dispatch_status': 'pending'})
        with mock.patch.object(live, 'require_known_dispatch'), mock.patch.object(live.batch, 'credit_lock', side_effect=contextlib.nullcontext), mock.patch.object(live.batch, 'credit_preflight'), mock.patch.object(live.batch, 'validate_worktree'), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'client') as client:
            with self.assertRaisesRegex(ValueError, 'Uncertain native staging receipt'):
                live.send(self.directory, 'distinct task', 'distinct')
            client.assert_not_called()
        self.assertEqual(live.read(self.directory)['current_request_id'], 'm')
        self.assertEqual(json.loads((orphan / 'receipt.json').read_text())['dispatch_status'], 'pending')

    def test_question_clears_idle_grace_even_with_unchanged_assistant(self):
        api = transport.NativeClient('http://127.0.0.1:1', 'fixture', '/tmp')
        messages = [{'info': {'id': 'a', 'role': 'user'}, 'parts': [{'type': 'text', 'text': 'task'}]},
            {'info': {'id': 'b', 'role': 'assistant', 'parentID': 'a', 'time': {}}, 'parts': []}]
        clock = [0.0]
        native = ['idle']
        questions = [[]]
        with mock.patch.object(api, 'messages_since', return_value=messages), mock.patch.object(api, 'questions', side_effect=lambda _: questions[0]), mock.patch.object(api, 'request', side_effect=lambda *a: {'s': {'type': native[0]}}), mock.patch.object(transport.time, 'monotonic', side_effect=lambda: clock[0]):
            self.assertNotEqual(api.snapshot('s', 'a')['status'], 'incomplete')
            clock[0] = transport.DISPATCH_GRACE_SECONDS + 1
            native[0], questions[0] = 'busy', [{'id': 'q'}]
            self.assertEqual(api.snapshot('s', 'a')['status'], 'needs_input')
            self.assertNotIn(('s', 'a'), api.idle_unfinished)
            native[0], questions[0] = 'idle', []
            self.assertNotEqual(api.snapshot('s', 'a')['status'], 'incomplete')
            clock[0] += transport.DISPATCH_GRACE_SECONDS + 1
            self.assertEqual(api.snapshot('s', 'a')['status'], 'incomplete')


    def test_metadata_adoption_failure_leaves_staged_receipt_blocking_next_task(self):
        api = mock.Mock()
        api.stage.return_value = ('orphan', {})
        api.snapshot.return_value = {'status': 'complete', 'native_status': 'idle', 'request_id': 'm'}
        live.remember(self.directory, api.snapshot.return_value)
        atomic = live.atomic

        def fail_publication(path, value):
            if path == self.directory / 'metadata.json' and value.get('current_request_id') == 'orphan':
                raise OSError('metadata adoption failed')
            atomic(path, value)

        with mock.patch.object(live, 'require_known_dispatch'), mock.patch.object(live.batch, 'credit_lock', side_effect=contextlib.nullcontext), mock.patch.object(live.batch, 'credit_preflight'), mock.patch.object(live.batch, 'validate_worktree'), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'remember'), mock.patch.object(live, 'client', return_value=api):
            with mock.patch.object(live, 'atomic', side_effect=fail_publication):
                with self.assertRaisesRegex(OSError, 'metadata adoption failed'):
                    live.send(self.directory, 'first task', 'first')
            api.dispatch.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Uncertain native staging receipt'):
                live.send(self.directory, 'second task', 'second')
            api.stage.assert_called_once()
            api.dispatch.assert_not_called()

    def test_batch_task_durability_failure_prevents_launch(self):
        args, key = self.batch_args()
        with mock.patch.object(worker, 'STATE', self.root), mock.patch.object(worker, 'KEY', key), mock.patch.object(worker, 'durable_text', side_effect=OSError('task fsync failed')) as durable, mock.patch.object(worker.subprocess, 'Popen') as launch:
            with worker.credit_lock(): worker.credit_save(False, None)
            with self.assertRaisesRegex(OSError, 'task fsync failed'):
                worker.execute(args)
            self.assertEqual(durable.call_args.args[0].name, 'task.txt')
            launch.assert_not_called()

    def test_managed_task_durability_failure_prevents_staging(self):
        api = mock.Mock()
        api.snapshot.return_value = {'status': 'complete', 'native_status': 'idle', 'request_id': 'm'}
        live.remember(self.directory, api.snapshot.return_value)
        with mock.patch.object(live, 'require_known_dispatch'), mock.patch.object(live.batch, 'credit_lock', side_effect=contextlib.nullcontext), mock.patch.object(live.batch, 'credit_preflight'), mock.patch.object(live.batch, 'validate_worktree'), mock.patch.object(live, 'ensure_server'), mock.patch.object(live, 'remember'), mock.patch.object(live, 'client', return_value=api), mock.patch.object(worker, 'durable_text', side_effect=OSError('task fsync failed')) as durable:
            with self.assertRaisesRegex(OSError, 'task fsync failed'):
                live.send(self.directory, 'durable task', 'durable')
            self.assertEqual(durable.call_args.args[0].name, 'task.txt')
            api.stage.assert_not_called()
            api.dispatch.assert_not_called()
