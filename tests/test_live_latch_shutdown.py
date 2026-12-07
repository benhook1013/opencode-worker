"""Retained native failures and shutdown must survive later control operations."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from urllib.error import URLError

import live_worker as live
import worker


class LiveLatchShutdownTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / ('a' * 32)
        self.directory.mkdir(mode=0o700)
        self.turn = self.directory / 'turn-one'
        self.turn.mkdir(mode=0o700)
        live.atomic(self.directory / 'metadata.json', {
            'session_id': 's', 'current_request_id': 'm', 'latest_turn': self.turn.name,
            'server_lifecycle': 'running', 'pending_dispatch': None})
        self.state = mock.patch.object(worker, 'STATE', self.root)
        self.state.start()
        self.addCleanup(self.state.stop)
        worker.credit_save(False, None)

    def publish_stopped_while_signalling(self):
        meta = live.read(self.directory)
        live.atomic(self.directory / 'metadata.json', {**meta, 'server_lifecycle': 'stopped'})

    def error_result(self):
        return {'request_id': 'm', 'status': 'failed', 'native_status': 'idle',
                'text': 'retained output', 'execution_observed': True,
                'error': {'name': 'APIError', 'data': {'code': 'insufficient_quota'}}}

    def test_reset_retained_and_stopped_reads_do_not_relatch_old_failure(self):
        result = self.error_result()
        live.remember(self.directory, result)
        self.assertTrue(worker.credit_state()['exhausted'])
        with worker.credit_lock():
            worker.credit_save(False, None)
        live.remember(self.directory, result)
        live.update(self.directory, server_lifecycle='stopped')
        self.assertEqual(live.status(self.directory)['text'], 'retained output')
        worker.credit_preflight()
        # A different request with the same provider failure still closes dispatch.
        live.update(self.directory, current_request_id='next', current_result=None)
        live.remember(self.directory, {**result, 'request_id': 'next'})
        self.assertTrue(worker.credit_state()['exhausted'])

    def test_reset_then_followup_can_dispatch_after_old_error_snapshot(self):
        result = self.error_result()
        live.remember(self.directory, result)
        with worker.credit_lock():
            worker.credit_save(False, None)
        live.update(self.directory, worktree=str(self.root), model='openai/gpt-6-luna', reasoning='high')
        api = mock.Mock()
        api.snapshot.return_value = result
        api.stage.return_value = ('next', {'parts': []})
        with mock.patch.object(live, 'ensure_server'), \
                mock.patch.object(worker, 'validate_worktree'), \
                mock.patch.object(live, 'client', return_value=api):
            sent = live.send(self.directory, 'next authorized task', 'new-submission')
        self.assertEqual(sent['request_id'], 'next')
        api.dispatch.assert_called_once()
        worker.credit_preflight()

    def test_observer_and_snapshot_share_request_latch_identity(self):
        result = self.error_result()
        event = {'type': 'session.error', 'properties': {
            'sessionID': 's', 'messageID': 'm', 'error': result['error']}}
        live.observe(self.directory, event)
        with worker.credit_lock():
            worker.credit_save(False, None)
        live.remember(self.directory, result)
        live.observe(self.directory, event)
        worker.credit_preflight()
        # A distinct supported exhaustion reason is new evidence.
        other = {'code': 'credit_balance_exhausted'}
        live.observe(self.directory, {'type': 'session.error', 'properties': {
            'sessionID': 's', 'messageID': 'm', 'error': other}})
        self.assertEqual(worker.credit_state()['reason'], 'credit_balance_exhausted')

    def test_shutdown_retains_result_before_signalling_owner(self):
        result = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                  'text': 'final output', 'execution_observed': True}
        api = mock.Mock()
        api.abort.return_value = False
        api.cancellation_status.return_value = 'idle'
        api.cancellation_snapshot.return_value = result
        def signal(meta, kind, signum):
            self.assertEqual(api.mock_calls, [mock.call.abort('s'), mock.call.cancellation_status('s', deadline=mock.ANY),
                                              mock.call.cancellation_snapshot('s', 'm')])
            self.assertEqual(live.read(self.directory)['current_result'], result)
            self.assertEqual((self.turn / 'result.txt').read_text(), 'final output')
            self.publish_stopped_while_signalling()
            return True
        with mock.patch.object(live, 'client', return_value=api), \
                mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
        stopped.assert_called_once()

    def test_shutdown_requires_final_interruption_metadata_and_tolerates_projection_failure(self):
        result = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle',
                  'text': 'final output', 'error': {'name': 'MessageAbortedError'},
                  'observed_at_ns': 10, 'observed_boot_id': 'fixture'}
        atomic = live.atomic
        sync_directory = worker.sync_directory
        for failure in ('metadata', 'stale', 'fallback_sync', 'projections'):
            with self.subTest(failure=failure):
                retained = result if failure == 'fallback_sync' else None
                if failure == 'stale':
                    retained = {**result, 'status': 'running', 'observed_at_ns': 20}
                live.update(self.directory, current_result=retained, server_lifecycle='running')
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_snapshot.return_value = result
                if failure == 'fallback_sync':
                    api.cancellation_snapshot.side_effect = OSError('final observation unavailable')
                    api.cancellation_shutdown_idle.return_value = True

                def write(path, data):
                    if (failure == 'metadata' and path.name == 'metadata.json'
                            and data.get('current_result') == result):
                        raise OSError('authoritative metadata write failed')
                    if failure == 'projections' and path.name == 'status.json':
                        raise OSError('status projection failed')
                    return atomic(path, data)

                def signal(meta, kind, signum):
                    self.assertEqual(live.read(self.directory)['current_result'], result)
                    self.publish_stopped_while_signalling()
                    return True

                inject_fallback_sync_failure = failure == 'fallback_sync'
                fallback_sync_attempts = []

                def sync(path):
                    if failure == 'fallback_sync' and path == self.directory and api.cancellation_shutdown_idle.call_count == 1:
                        fallback_sync_attempts.append(path)
                        if inject_fallback_sync_failure:
                            raise OSError('retained metadata directory sync failed')
                    return sync_directory(path)

                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'atomic', side_effect=write),
                      mock.patch.object(worker, 'durable_text', side_effect=OSError('text projection failed')),
                      mock.patch.object(worker, 'sync_directory', side_effect=sync),
                      mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors):
                    if failure == 'projections':
                        self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                        self.assertIn('status projection failed', errors.getvalue())
                        self.assertIn('text projection failed', errors.getvalue())
                        stopped.assert_called_once()
                    else:
                        with self.assertRaisesRegex(ValueError, 'Could not durably retain the final interruption.*Retry shutdown') as rejected:
                            live.main(['shutdown', self.directory.name])
                        stopped.assert_not_called()
                        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')
                        self.assertEqual(live.read(self.directory)['current_result'], retained)
                        if failure == 'fallback_sync':
                            self.assertIn('retained metadata directory sync failed', str(rejected.exception))
                            self.assertEqual(fallback_sync_attempts, [self.directory])
                            # Same retained diagnostic result and unavailable snapshot:
                            # only the directory sync outcome differs on this retry.
                            inject_fallback_sync_failure = False
                            api.cancellation_shutdown_idle.reset_mock()
                            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                            self.assertEqual(fallback_sync_attempts, [self.directory, self.directory])
                            stopped.assert_called_once()

    def test_shutdown_retains_complete_and_failed_results_before_optional_projections(self):
        atomic = live.atomic
        durable_text = worker.durable_text
        result_text = self.turn / 'result.txt'
        status_path = self.turn / 'status.json'
        for state in ('complete', 'failed'):
            with self.subTest(state=state):
                result = {'request_id': 'm', 'status': state, 'native_status': 'idle',
                          'text': f'{state} output', 'execution_observed': True}
                if state == 'failed':
                    result['error'] = {'name': 'FixtureFailure', 'data': {'message': 'details retained'}}
                live.update(self.directory, current_result=None, server_lifecycle='running', stop_requested=False,
                            worktree=str(self.root), model='openai/gpt-6-luna', reasoning='high')
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_snapshot.return_value = result
                api.snapshot.return_value = result
                api.stage.return_value = ('next', {})

                def fail_metadata(path, value):
                    if path.name == 'metadata.json' and value.get('current_result') == result:
                        raise OSError('terminal metadata write failed')
                    return atomic(path, value)

                def fail_status(path, value):
                    if path == status_path:
                        self.assertEqual(live.read(self.directory)['current_result'], result)
                        raise OSError('status projection failed')
                    return atomic(path, value)

                def fail_text(path, text):
                    if path == result_text:
                        self.assertEqual(live.read(self.directory)['current_result'], result)
                        raise OSError('text projection failed')
                    return durable_text(path, text)

                def signal(*args):
                    self.assertEqual(live.read(self.directory)['current_result'], result)
                    self.publish_stopped_while_signalling()
                    return True

                def launch(*args):
                    live.update(self.directory, server_lifecycle='running', stop_requested=False)

                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'ensure_server', side_effect=launch),
                      mock.patch.object(worker, 'validate_worktree'),
                      mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors):
                    with (mock.patch.object(live, 'atomic', side_effect=fail_metadata),
                          self.assertRaisesRegex(ValueError, 'final terminal result.*terminal metadata write failed')):
                        live.main(['shutdown', self.directory.name])
                    stopped.assert_not_called()
                    self.assertIsNone(live.read(self.directory)['current_result'])
                    with (mock.patch.object(live, 'atomic', side_effect=fail_status),
                          mock.patch.object(worker, 'durable_text', side_effect=fail_text)):
                        self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                        stopped.assert_called_once()
                        self.assertIn('status projection failed', errors.getvalue())
                        self.assertIn('text projection failed', errors.getvalue())
                        status = live.status(self.directory)
                        self.assertEqual({key: status[key] for key in result}, result)
                        with self.assertRaisesRegex(ValueError, 'no task was staged'):
                            live.send(self.directory, 'new task', f'new-{state}')
                        api.stage.assert_not_called()
                    api.stage.return_value = (f'next-{state}', {})
                    self.assertEqual(live.send(self.directory, 'new task', f'new-{state}')['request_id'], f'next-{state}')
                    self.assertEqual(result_text.read_text(), result['text'])
                    self.assertEqual(json.loads(status_path.read_text()), result)
                    self.assertEqual(live.read(self.directory)['current_request_id'], f'next-{state}')
                # The other subtest starts with the same original worker cursor.
                live.update(self.directory, current_request_id='m', latest_turn=self.turn.name)

    def test_shutdown_retains_quota_result_when_credit_guard_is_unavailable(self):
        result = self.error_result()
        api = mock.Mock()
        api.abort.return_value = False
        api.cancellation_status.return_value = 'idle'
        api.cancellation_snapshot.return_value = result
        (self.root / 'credit-guard.json').unlink()

        def signal(*args):
            self.assertEqual(live.read(self.directory)['current_result'], result)
            with self.assertRaisesRegex(ValueError, 'API dispatch refused'):
                worker.credit_preflight()
            self.publish_stopped_while_signalling()
            return True

        with (mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
        stopped.assert_called_once()
        self.assertIn('update the shared credit guard after retaining the final result', errors.getvalue())
        self.assertFalse(live.read(self.directory).get('credit_latched_errors'))
        for action in ('status', 'result'):
            with (self.subTest(action=action), contextlib.redirect_stdout(io.StringIO()) as output,
                  contextlib.redirect_stderr(io.StringIO()) as warning):
                self.assertEqual(live.main([action, self.directory.name]), 0)
                if action == 'status':
                    status = json.loads(output.getvalue())
                    self.assertEqual(status['status'], 'failed')
                    self.assertEqual(status['error'], result['error'])
                    self.assertEqual(status['text'], result['text'])
                else:
                    self.assertEqual(output.getvalue().strip(), result['text'])
                self.assertIn('update the shared credit guard for the retained stopped result', warning.getvalue())
                with self.assertRaisesRegex(ValueError, 'API dispatch refused'):
                    worker.credit_preflight()

    def test_shutdown_exit_budget_starts_after_the_signal(self):
        result = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        api = mock.Mock()
        api.cancellation_snapshot.return_value = result
        meta = live.read(self.directory)
        now = 100.0

        def snapshot(session, request):
            nonlocal now
            now += live.SHUTDOWN_IDLE_SECONDS
            return result

        def signal(*args):
            nonlocal now
            now += 1
            return True

        api.cancellation_snapshot.side_effect = snapshot
        with (mock.patch.object(live.time, 'monotonic', side_effect=lambda: now),
              mock.patch.object(live, 'observe_shutdown_idle') as idle,
              mock.patch.object(live, 'signal_owned', side_effect=signal),
              mock.patch.object(live, 'wait_for_shutdown') as exit_wait):
            live.finish_shutdown(self.directory, api, meta)
        idle.assert_called_once_with(api, 's', 100.0 + live.SHUTDOWN_IDLE_SECONDS)
        exit_wait.assert_called_once_with(self.directory, meta, True, now + 10)

    def test_shutdown_does_not_signal_without_idle_confirmation(self):
        api = mock.Mock()
        api.abort.return_value = False
        api.cancellation_status.side_effect = OSError('lost native cleanup confirmation')
        with mock.patch.object(live, 'client', return_value=api), \
                mock.patch.object(live, 'signal_owned') as stopped:
            with self.assertRaisesRegex(ValueError, 'lost native cleanup confirmation'):
                live.main(['shutdown', self.directory.name])
        self.assertEqual(api.mock_calls, [mock.call.abort('s'), mock.call.cancellation_status('s', deadline=mock.ANY)])
        stopped.assert_not_called()
        self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')

    def test_shutdown_uses_retained_terminal_and_fresh_idle_after_snapshot_failure(self):
        result = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        live.remember(self.directory, result)
        api = mock.Mock()
        api.abort.return_value = False
        api.cancellation_status.side_effect = [TimeoutError('first poll'), 'idle']
        api.cancellation_shutdown_idle.side_effect = [TimeoutError('recheck poll'), True]
        api.cancellation_snapshot.side_effect = OSError('lost terminal observation')

        def signal(meta, kind, signum):
            self.assertEqual(api.mock_calls, [mock.call.abort('s'), mock.call.cancellation_status('s', deadline=mock.ANY),
                                              mock.call.cancellation_status('s', deadline=mock.ANY),
                                              mock.call.cancellation_snapshot('s', 'm'),
                                              mock.call.cancellation_shutdown_idle('s', deadline=mock.ANY),
                                              mock.call.cancellation_shutdown_idle('s', deadline=mock.ANY)])
            self.publish_stopped_while_signalling()
            return True

        with (mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
              contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
        stopped.assert_called_once()
        self.assertEqual(json.loads(output.getvalue())['status'], 'stopped')
        self.assertIn('after the first native idle check: lost terminal observation', errors.getvalue())

    def test_shutdown_only_signals_for_durable_result_matching_final_observation(self):
        observed = {'session_id': 's', 'request_id': 'm', 'status': 'failed', 'native_status': 'idle',
                    'text': 'partial output', 'error': {'name': 'FirstError'},
                    'observed_boot_id': 'boot', 'observed_at_ns': 10}
        for change in ({}, {'status': 'interrupted'}, {'text': 'conflicting text'}, {'error': {'name': 'OtherError'}}):
            with self.subTest(change=change):
                live.update(self.directory, server_lifecycle='running', stop_requested=False, current_result=None)
                retained = {**observed, 'observed_at_ns': 20, **change}
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'

                def snapshot(*args):
                    live.remember(self.directory, retained)
                    return observed

                def signal(*args):
                    with self.assertRaises(BlockingIOError), live.locked(self.directory / 'metadata.lock', blocking=False):
                        pass
                    self.publish_stopped_while_signalling()
                    return True

                api.cancellation_snapshot.side_effect = snapshot
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
                      contextlib.redirect_stdout(io.StringIO())):
                    if change:
                        with self.assertRaisesRegex(ValueError, 'conflicts with the final native observation'):
                            live.main(['shutdown', self.directory.name])
                        stopped.assert_not_called()
                    else:
                        self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                        stopped.assert_called_once()
                self.assertEqual(live.read(self.directory)['current_result'], retained)

    def test_shutdown_snapshot_failure_requires_fresh_idle_and_exact_terminal_proof(self):
        terminal = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        grace = {**terminal, 'status': 'incomplete', 'incomplete_reason': 'dispatched_without_execution'}
        for recheck, retained, pending in (
                ('busy', terminal, None), ('idle', None, None), ('idle', grace, None),
                ('idle', {**terminal, 'request_id': 'other'}, None), ('idle', terminal, self.turn.name)):
            with self.subTest(recheck=recheck, retained=retained, pending=pending):
                live.update(self.directory, current_result=retained, pending_dispatch=pending)
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_shutdown_idle.return_value = recheck == 'idle'
                api.cancellation_snapshot.side_effect = OSError('lost terminal observation')
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned') as stopped,
                      contextlib.redirect_stderr(io.StringIO()),
                      self.assertRaisesRegex(ValueError, 'fresh idle and exact terminal evidence are required')):
                    live.main(['shutdown', self.directory.name])
                api.cancellation_status.assert_called_once_with('s', deadline=mock.ANY)
                api.cancellation_shutdown_idle.assert_called_once_with('s', deadline=mock.ANY)
                stopped.assert_not_called()
                self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')

    def test_shutdown_snapshot_failure_preserves_backend_when_question_recheck_is_unsafe(self):
        terminal = {'request_id': 'm', 'status': 'interrupted', 'native_status': 'idle'}
        pending = [{'sessionID': 's', 'id': 'pending'}]
        for samples in ([{}, pending], [{}, {}], [{}, [None]], [{}, OSError('questions unavailable')],
                        [{}, [], {}, pending], [{}, [], {}, OSError('final questions unavailable')]):
            with self.subTest(samples=samples):
                live.update(self.directory, current_result=terminal)
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_snapshot.side_effect = OSError('lost terminal observation')
                # Exercise the exact child reader with mocked transport, no process or socket.
                child = live.NativeClient('http://127.0.0.1:1', '', str(self.root))
                with mock.patch.object(child, 'request', side_effect=samples) as request:
                    api.cancellation_shutdown_idle.side_effect = (
                        lambda session, **_: child._cancellation_shutdown_idle(session))
                    with (mock.patch.object(live, 'client', return_value=api),
                          mock.patch.object(live, 'signal_owned') as stopped,
                          contextlib.redirect_stderr(io.StringIO()),
                          self.assertRaisesRegex(ValueError, 'cleanup not confirmed')):
                        live.main(['shutdown', self.directory.name])
                    reads = [mock.call('GET', '/session/status'), mock.call('GET', '/question')]
                    self.assertEqual(request.call_args_list, reads * (len(samples) // 2))
                api.cancellation_shutdown_idle.assert_called_once_with('s', deadline=mock.ANY)
                stopped.assert_not_called()
                self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')
                self.assertEqual(live.read(self.directory)['current_result'], terminal)

    def test_shutdown_question_recheck_requires_final_idle_and_budget(self):
        child = live.NativeClient('http://127.0.0.1:1', '', str(self.root))
        reads = [mock.call('GET', '/session/status'), mock.call('GET', '/question')] * 2
        unrelated = [{'sessionID': 'other', 'id': 'q'}]
        for samples, idle in (([{}, [], {}, []], True),
                              ([{}, unrelated, {}, unrelated], True),
                              ([{}, [], {'s': {'type': 'busy'}}], False)):
            with self.subTest(samples=samples):
                with mock.patch.object(child, 'request', side_effect=samples) as request:
                    self.assertIs(child._cancellation_shutdown_idle('s'), idle)
                self.assertEqual(request.call_args_list, reads[:len(samples)])
        with mock.patch.object(child, '_cancellation_observation', return_value={'result': True}) as bounded:
            self.assertIs(child.cancellation_shutdown_idle('s', deadline=123.0), True)
        bounded.assert_called_once_with('shutdown_idle', 's', deadline=123.0)

    def test_shutdown_does_not_signal_when_post_idle_snapshot_shows_activity(self):
        for activity in ({'status': 'running', 'native_status': 'busy'},
                         {'status': 'running', 'native_status': 'retry'},
                         {'status': 'needs_input', 'native_status': 'idle', 'questions': [{'id': 'question'}]},
                         {'status': 'queued', 'native_status': 'idle'}):
            with self.subTest(activity=activity):
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_snapshot.return_value = {'request_id': 'm', **activity}
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned') as stopped,
                      self.assertRaisesRegex(ValueError, 'cleanup not confirmed')):
                    live.main(['shutdown', self.directory.name])
                self.assertEqual(api.mock_calls, [mock.call.abort('s'), mock.call.cancellation_status('s', deadline=mock.ANY),
                                                  mock.call.cancellation_snapshot('s', 'm')])
                stopped.assert_not_called()
                self.assertEqual(live.read(self.directory)['server_lifecycle'], 'running')

    def test_shutdown_preserves_exact_activity_overlapping_final_observation(self):
        final = {'session_id': 's', 'request_id': 'm', 'status': 'complete', 'native_status': 'idle',
                 'text': 'terminal', 'execution_observed': True,
                 'observed_boot_id': 'boot', 'observation_started_at_ns': 25, 'observed_at_ns': 40}
        for status, phase, started, ended, reject in (
                ('running', 'busy', 10, 30, True),
                ('needs_input', 'idle', 10, 25, True),
                ('running', 'retry', 41, 50, True),
                ('running', 'busy', 10, 20, False)):
            with self.subTest(status=status, phase=phase, started=started, ended=ended):
                active = {'session_id': 's', 'request_id': 'm', 'status': status, 'native_status': phase,
                          'text': 'in progress', 'execution_observed': True,
                          'observed_boot_id': 'boot', 'observation_started_at_ns': started, 'observed_at_ns': ended}
                if status == 'needs_input':
                    active['questions'] = [{'id': 'fixture-question'}]
                live.update(self.directory, current_result=None, server_lifecycle='running', stop_requested=False)
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'

                def snapshot(*_):
                    live.remember(self.directory, active)
                    return final

                def signal(*_):
                    self.publish_stopped_while_signalling()
                    return True

                api.cancellation_snapshot.side_effect = snapshot
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned', side_effect=signal) as stopped,
                      contextlib.redirect_stdout(io.StringIO())):
                    if reject:
                        with self.assertRaisesRegex(ValueError, 'activity was retained during or after'):
                            live.main(['shutdown', self.directory.name])
                        stopped.assert_not_called()
                    else:
                        self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                        stopped.assert_called_once()
                meta = live.read(self.directory)
                self.assertEqual(meta['server_lifecycle'], 'running' if reject else 'stopped')
                self.assertEqual(meta['current_result'], active if reject else final)

    def test_shutdown_old_exit_does_not_clear_a_replacement_backend(self):
        old = {'owner_pid': 12, 'owner_start_ticks': '100', 'owner_pgid': 12,
               'native_server_pid': 13, 'native_server_start_ticks': '101', 'native_server_pgid': 13}
        replacement = {'owner_pid': 24, 'owner_start_ticks': '200', 'owner_pgid': 24,
                       'native_server_pid': 25, 'native_server_start_ticks': '201', 'native_server_pgid': 25}
        reused_pid = {**old, 'native_server_start_ticks': '202'}
        for lifecycle, identity in (('starting', old), ('running', replacement), ('running', reused_pid),
                                    ('stopped', None)):
            with self.subTest(lifecycle=lifecycle, identity=identity):
                live.update(self.directory, server_lifecycle='running', **old)
                api = mock.Mock()
                api.abort.return_value = False
                api.cancellation_status.return_value = 'idle'
                api.cancellation_snapshot.return_value = {'request_id': 'm', 'status': 'interrupted'}

                def exited(meta):
                    self.assertEqual(meta['native_server_pid'], old['native_server_pid'])
                    if identity:
                        live.update(self.directory, server_lifecycle=lifecycle, **identity)
                    return True

                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'signal_owned', return_value=True) as signalled,
                      mock.patch.object(live, 'native_process_exited', side_effect=exited),
                      contextlib.redirect_stdout(io.StringIO())):
                    if identity:
                        with self.assertRaisesRegex(ValueError, 'backend changed during shutdown'):
                            live.main(['shutdown', self.directory.name])
                    else:
                        self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                signalled.assert_called_once()
                meta = live.read(self.directory)
                self.assertEqual(meta['server_lifecycle'], lifecycle)
                for key, value in (identity or {'owner_pid': None, 'native_server_pid': None}).items():
                    self.assertEqual(meta[key], value)

    def test_stopped_cancel_resolves_or_clears_only_retained_timeout(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        for status in ('interrupted', 'incomplete'):
            with self.subTest(status=status):
                retained = {'request_id': 'm', 'status': status, 'text': 'retained'}
                if status == 'incomplete':
                    retained['incomplete_reason'] = 'dispatched_without_execution'
                live.update(self.directory, server_lifecycle='stopped', request_cancellation=None,
                            current_result=retained, pending_timeout_cancellation=pending)
                with (mock.patch.object(live, 'client') as client, mock.patch.object(live, 'ensure_server') as launch,
                      contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(live.main(['cancel', self.directory.name]), 0)
                client.assert_not_called()
                launch.assert_not_called()
                meta = live.read(self.directory)
                self.assertEqual(meta['server_lifecycle'], 'stopped')
                self.assertIsNone(meta['pending_timeout_cancellation'])
                if status == 'interrupted':
                    self.assertEqual(meta['request_cancellation'], pending)
                    self.assertEqual(meta['current_result']['reason'], 'timeout')
                else:
                    self.assertIsNone(meta['request_cancellation'])
                    self.assertEqual(meta['current_result'], retained)

    def test_stopped_cancel_preserves_qualified_timeout_when_dispatch_confirmation_fails(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial',
                       'execution_observed': True}
        live.remember(self.directory, interrupted)
        live.update(self.directory, server_lifecycle='stopped', pending_timeout_cancellation=pending,
                    pending_dispatch=self.turn.name)
        receipt = self.turn / 'receipt.json'
        live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'pending'})
        atomic = live.atomic

        def fail_confirmation(path, value):
            if path == receipt:
                raise OSError('dispatch receipt unavailable')
            return atomic(path, value)

        with (mock.patch.object(live, 'client') as client, contextlib.redirect_stdout(io.StringIO())):
            with (mock.patch.object(live, 'atomic', side_effect=fail_confirmation),
                  self.assertRaisesRegex(ValueError, 'pending timeout was retained.*dispatch receipt unavailable')):
                live.main(['cancel', self.directory.name])
            meta = live.read(self.directory)
            self.assertEqual(meta['pending_timeout_cancellation'], pending)
            self.assertEqual(meta['pending_dispatch'], self.turn.name)
            self.assertEqual(meta['current_result'], interrupted)
            self.assertEqual(json.loads(receipt.read_text())['dispatch_status'], 'pending')
            self.assertEqual(live.main(['cancel', self.directory.name]), 0)
            self.assertEqual(json.loads(receipt.read_text())['dispatch_status'], 'confirmed')

        client.assert_not_called()
        meta = live.read(self.directory)
        self.assertEqual(meta['request_cancellation'], pending)
        self.assertIsNone(meta['pending_timeout_cancellation'])
        self.assertIsNone(meta['pending_dispatch'])
        self.assertEqual(meta['current_result'], {**interrupted, **live.batch.timeout_diagnostic(2)})

    def test_stopped_cancel_syncs_visible_confirmation_before_clearing_pending(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        interrupted = {'request_id': 'm', 'status': 'interrupted', 'text': 'partial',
                       'execution_observed': True}
        live.remember(self.directory, interrupted)
        live.update(self.directory, server_lifecycle='stopped', pending_timeout_cancellation=pending,
                    pending_dispatch=self.turn.name)
        receipt = self.turn / 'receipt.json'
        live.atomic(receipt, {'request_id': 'm', 'dispatch_status': 'pending'})
        atomic = live.atomic
        original_sync = worker.sync_directory

        def interrupted_confirm(path, value):
            atomic(path, value)
            if path == receipt and value.get('dispatch_status') == 'confirmed':
                raise OSError('visible confirmation not synced')

        def fail_visible_confirmation(path):
            if path == self.turn and json.loads(receipt.read_text())['dispatch_status'] == 'confirmed':
                raise OSError('visible confirmation not synced')
            return original_sync(path)

        with (mock.patch.object(live, 'client') as client,
              mock.patch.object(live, 'ensure_server') as launch,
              contextlib.redirect_stdout(io.StringIO())):
            for interruption in (mock.patch.object(live, 'atomic', side_effect=interrupted_confirm),
                                 mock.patch.object(worker, 'sync_directory', side_effect=fail_visible_confirmation)):
                with interruption, self.assertRaisesRegex(
                        ValueError, 'pending timeout was retained.*visible confirmation not synced'):
                    live.main(['cancel', self.directory.name])
                self.assertEqual(json.loads(receipt.read_text())['dispatch_status'], 'confirmed')
                meta = live.read(self.directory)
                self.assertEqual(meta['pending_timeout_cancellation'], pending)
                self.assertEqual(meta['pending_dispatch'], self.turn.name)
            self.assertEqual(live.main(['cancel', self.directory.name]), 0)
        client.assert_not_called()
        launch.assert_not_called()
        meta = live.read(self.directory)
        self.assertEqual(meta['request_cancellation'], pending)
        self.assertIsNone(meta['pending_timeout_cancellation'])
        self.assertIsNone(meta['pending_dispatch'])

    def test_stopped_cancel_does_not_touch_replacement_cursor(self):
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        live.update(self.directory, server_lifecycle='stopped', pending_timeout_cancellation=pending)
        lock = live.locked

        @contextlib.contextmanager
        def replace_on_launch_lock(path, **kwargs):
            with lock(path, **kwargs):
                if path.name == 'launch.lock':
                    live.update(self.directory, current_request_id='replacement')
                yield

        with (mock.patch.object(live, 'locked', side_effect=replace_on_launch_lock),
              mock.patch.object(live, 'client') as client,
              mock.patch.object(live, 'recover_manual_dispatch') as recover,
              self.assertRaisesRegex(ValueError, 'backend changed before stopped cancellation')):
            live.main(['cancel', self.directory.name])
        client.assert_not_called()
        recover.assert_not_called()
        meta = live.read(self.directory)
        self.assertEqual(meta['server_lifecycle'], 'stopped')
        self.assertEqual(meta['current_request_id'], 'replacement')
        self.assertEqual(meta['pending_timeout_cancellation'], pending)

    def test_orphan_shutdown_requires_owner_exit_and_exact_idle_without_touching_result(self):
        retained = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                    'incomplete_reason': 'dispatched_without_execution', 'text': 'retained'}
        live.remember(self.directory, retained)
        safe = {'session_id': 's', **retained}
        for outcome, observation in (('owner alive', safe),
                                     ('wrong request', {**safe, 'request_id': 'other'}),
                                     ('active', {**safe, 'native_status': 'busy'}),
                                     ('definitive', {**safe, 'status': 'interrupted'}),
                                     ('unverified native', safe), ('success', safe)):
            with self.subTest(outcome=outcome):
                live.update(self.directory, server_lifecycle='running', owner_pid=12, owner_start_ticks='100',
                            owner_pgid=12, native_server_pid=13, native_server_start_ticks='101', native_server_pgid=13)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = observation
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'recorded_process_exited', return_value=outcome != 'owner alive'),
                      mock.patch.object(live, 'native_process_exited', return_value=outcome == 'success'),
                      mock.patch.object(live, 'signal_owned', return_value=outcome == 'success') as signal_owned,
                      contextlib.redirect_stdout(io.StringIO())):
                    if outcome == 'success':
                        self.assertEqual(live.main(['shutdown', self.directory.name, '--orphan']), 0)
                    else:
                        with self.assertRaises(ValueError):
                            live.main(['shutdown', self.directory.name, '--orphan'])
                if outcome in ('success', 'unverified native'):
                    signal_owned.assert_called_once()
                    self.assertEqual(signal_owned.call_args.args[1], 'native_server')
                else:
                    signal_owned.assert_not_called()
                api.abort.assert_not_called()
                latest = live.read(self.directory)
                self.assertEqual(latest['current_result'], retained)
                self.assertEqual(latest['server_lifecycle'], 'stopped' if outcome == 'success' else 'running')
                self.assertEqual((self.turn / 'result.txt').read_text(), 'retained')

    def test_orphan_signal_delivery_without_exit_confirmation_keeps_backend_running(self):
        retained = {'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                    'incomplete_reason': 'dispatched_without_execution', 'text': 'retained'}
        live.remember(self.directory, retained)
        live.update(self.directory, server_lifecycle='running',
                    owner_pid=12, owner_start_ticks='100', owner_pgid=12,
                    native_server_pid=13, native_server_start_ticks='101', native_server_pgid=13)
        api = mock.Mock()
        api.cancellation_snapshot.return_value = {'session_id': 's', **retained}
        before = live.read(self.directory)
        with (mock.patch.object(live, 'client', return_value=api),
              mock.patch.object(live, 'recorded_process_exited', return_value=True),
              mock.patch.object(live, 'native_process_exited', return_value=False) as exited,
              mock.patch.object(live, 'signal_owned', return_value=True) as signalled,
              mock.patch.object(live.time, 'monotonic', side_effect=[100, 109, 110]),
              mock.patch.object(live.time, 'sleep') as sleep,
              self.assertRaisesRegex(ValueError, 'Backend shutdown not confirmed')):
            live.main(['shutdown', self.directory.name, '--orphan'])
        signalled.assert_called_once_with(before, 'native_server', live.signal.SIGTERM)
        self.assertEqual(exited.call_args_list, [mock.call(before), mock.call(before)])
        sleep.assert_called_once_with(0.05)
        self.assertEqual(live.read(self.directory), before)
        self.assertEqual((self.turn / 'result.txt').read_text(), 'retained')

    def test_orphan_shutdown_keeps_useful_partial_or_preserves_stronger_terminal_result(self):
        partial = {'session_id': 's', 'request_id': 'm', 'status': 'incomplete',
                   'native_status': 'idle', 'incomplete_reason': 'idle_unfinished_assistant',
                   'execution_observed': True, 'text': 'fresh partial'}
        pending = {'request_id': 'm', 'timeout_seconds': 2}
        for outcome, prior in (
                ('capture', {'status': 'running', 'text': 'old partial'}),
                ('preserve', {'status': 'complete', 'text': 'finished'}),
                ('projection failure', {'status': 'incomplete', 'text': 'old partial',
                                        'incomplete_reason': 'idle_unfinished_assistant'}),
                ('metadata failure', {'status': 'running', 'text': 'old partial'})):
            with self.subTest(outcome=outcome):
                prior = {'session_id': 's', 'request_id': 'm', **prior}
                live.update(self.directory, server_lifecycle='running', pending_timeout_cancellation=pending,
                            current_result=prior, owner_pid=12, owner_start_ticks='100',
                            owner_pgid=12, native_server_pid=13, native_server_start_ticks='101', native_server_pgid=13)
                api = mock.Mock()
                api.cancellation_snapshot.return_value = partial
                expected = prior if outcome in ('preserve', 'metadata failure') else partial
                atomic = live.atomic

                def save(path, value):
                    if outcome == 'metadata failure' and path.name == 'metadata.json' and value.get('current_result') == partial:
                        raise OSError('metadata unavailable')
                    if outcome == 'projection failure' and path.name == 'status.json':
                        raise OSError('status unavailable')
                    atomic(path, value)

                def signal_backend(saved, kind, sig):
                    self.assertEqual(kind, 'native_server')
                    with self.assertRaises(BlockingIOError), live.locked(self.directory / 'metadata.lock', blocking=False):
                        pass
                    meta = live.read(self.directory)
                    self.assertEqual(meta['current_result'], expected)
                    self.assertEqual(meta['pending_timeout_cancellation'], pending)
                    self.assertIsNone(meta.get('request_cancellation'))
                    return True

                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'recorded_process_exited', return_value=True),
                      mock.patch.object(live, 'native_process_exited', return_value=True),
                      mock.patch.object(live, 'signal_owned', side_effect=signal_backend) as signalled,
                      mock.patch.object(live, 'atomic', side_effect=save),
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr):
                    if outcome == 'metadata failure':
                        with self.assertRaisesRegex(ValueError, 'Could not durably retain the orphan result'):
                            live.main(['shutdown', self.directory.name, '--orphan'])
                        signalled.assert_not_called()
                    else:
                        self.assertEqual(live.main(['shutdown', self.directory.name, '--orphan']), 0)
                        signalled.assert_called_once()
                self.assertEqual(live.read(self.directory)['current_result'], expected)
                api.abort.assert_not_called()
                if outcome == 'projection failure':
                    self.assertIn('status unavailable', stderr.getvalue())
                    self.assertEqual(live.status(self.directory)['text'], 'fresh partial')
                    self.assertEqual(json.loads((self.turn / 'status.json').read_text()), partial)

    def test_recorded_zombie_owner_has_exited_before_reap(self):
        with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as owner:
            subproc = {'owner_pid': owner.pid, 'owner_start_ticks': live.process_identity(owner.pid)}
            self.assertIsNotNone(subproc['owner_start_ticks'])
            self.assertFalse(live.recorded_process_exited(subproc, 'owner'))
            owner.stdin.close()
            os.waitid(os.P_PID, owner.pid, os.WEXITED | os.WNOWAIT)
            self.assertEqual(live.process_stat(owner.pid), (subproc['owner_start_ticks'], 'Z'))
            self.assertTrue(live.recorded_process_exited(subproc, 'owner'))
        self.assertTrue(live.recorded_process_exited(subproc, 'owner'))
        self.assertFalse(live.recorded_process_exited({'owner_pid': subproc['owner_pid']}, 'owner'))

    def test_shutdown_accepts_durable_exact_idle_dispatch_refusal_without_replay(self):
        idle = {'session_id': 's', 'request_id': 'staged', 'native_status': 'idle', 'status': 'queued',
                'questions': [], 'execution_observed': False, 'current_user_request_observed': False,
                'observed_boot_id': 'boot', 'observation_started_at_ns': 25, 'observed_at_ns': 40}
        outcomes = ('refused', 'lost response', 'sync failure', 'questions', 'different request',
                    'prepared message present', 'absence unavailable', 'different session',
                    'execution observed', 'replacement', 'legacy visible', 'legacy missing',
                    'overlapping activity', 'older activity')
        for index, outcome in enumerate(outcomes):
            with self.subTest(outcome=outcome):
                directory = self.root / f'{index:032x}'
                worker.private_dir(directory)
                live.atomic(directory / 'metadata.json', {
                    'worktree': str(self.root), 'model': 'openai/gpt-6-luna', 'reasoning': 'high',
                    'stop_requested': False, 'server_lifecycle': 'running', 'session_id': 's',
                    'owner_pid': 12, 'owner_start_ticks': '100', 'owner_pgid': 12,
                    'native_server_pid': 13, 'native_server_start_ticks': '101', 'native_server_pgid': 13})
                api = mock.Mock()
                api.stage.return_value = ('staged', {})
                api.snapshot.side_effect = OSError('ordinary snapshot unavailable on follow-up')
                if outcome == 'lost response':
                    api.dispatch.side_effect = ConnectionResetError('connection reset after send')
                else:
                    api.dispatch.side_effect = URLError(ConnectionRefusedError('refused on connect'))
                api.cancellation_status.return_value = 'idle'
                api.abort.return_value = False
                overrides = {'questions': {'questions': ['pending']},
                             'different request': {'request_id': 'different'},
                             'different session': {'session_id': 'different'},
                             'legacy visible': {'current_user_request_observed': True},
                             'execution observed': {'execution_observed': True}}
                activity = None
                if outcome in ('overlapping activity', 'older activity'):
                    activity = {**idle, 'native_status': 'busy', 'status': 'running',
                                'observation_started_at_ns': 10,
                                'observed_at_ns': 30 if outcome == 'overlapping activity' else 20}

                def snapshot(*args):
                    if outcome == 'replacement':
                        live.update(directory, owner_pid=42, native_server_pid=43)
                    if activity is not None:
                        live.remember(directory, activity)
                    return {**idle, **overrides.get(outcome, {})}

                def unsent_snapshot(*args):
                    if outcome == 'absence unavailable':
                        raise TimeoutError('absence proof unavailable')
                    if outcome == 'prepared message present':
                        return {**idle, 'current_user_request_observed': True}
                    return snapshot(*args)

                api.cancellation_snapshot.side_effect = snapshot
                api.cancellation_unsent_snapshot.side_effect = unsent_snapshot

                def signal_owned(saved, kind, signum):
                    self.assertEqual(kind, 'owner')
                    latest = live.read(directory)
                    self.assertTrue(latest['stop_requested'])
                    self.assertEqual(latest['pending_dispatch'], saved['pending_dispatch'])
                    self.assertEqual(latest['current_result'], activity)
                    with self.assertRaises(BlockingIOError), live.locked(directory / 'metadata.lock', blocking=False):
                        pass
                    live.atomic(directory / 'metadata.json', {
                        **latest, 'server_lifecycle': 'stopped', 'owner_pid': None, 'native_server_pid': None})
                    return True

                stage_id = 'id-' + outcome
                with (mock.patch.object(live, 'client', return_value=api), mock.patch.object(live, 'ensure_server'),
                      mock.patch.object(worker, 'validate_worktree'),
                      mock.patch.object(live, 'signal_owned', side_effect=signal_owned) as signalled,
                      contextlib.redirect_stdout(io.StringIO())):
                    reason = 'uncertain native dispatch' if outcome == 'lost response' else 'refused before sending'
                    atomic = live.atomic

                    def save(path, value):
                        atomic(path, value)
                        if outcome == 'sync failure' and value.get('dispatch_delivery'):
                            raise OSError('refusal replace visible but directory sync failed')

                    if outcome == 'sync failure':
                        with (mock.patch.object(live, 'atomic', side_effect=save),
                              self.assertRaisesRegex(OSError, 'refusal replace visible')):
                            live.send(directory, 'task', stage_id)
                    else:
                        with self.assertRaisesRegex(ValueError, reason):
                            live.send(directory, 'task', stage_id)
                    meta = live.read(directory)
                    turn = directory / meta['pending_dispatch']
                    receipt = json.loads((turn / 'receipt.json').read_text())
                    self.assertEqual(receipt['dispatch_status'], 'pending')
                    self.assertIs(receipt['dispatch_prepared_locally'], True)
                    self.assertEqual(receipt.get('dispatch_delivery'),
                                     None if outcome == 'lost response' else 'refused_before_send')
                    if outcome.startswith('legacy'):
                        # Restore the earlier format whose noReply step made the native request visible.
                        receipt.pop('dispatch_prepared_locally')
                        live.atomic(turn / 'receipt.json', receipt)
                    sync = worker.sync_directory

                    def check_sync(path):
                        if outcome == 'sync failure' and path == turn:
                            raise OSError('turn sync failed')
                        return sync(path)

                    with mock.patch.object(worker, 'sync_directory', side_effect=check_sync):
                        if outcome in ('refused', 'legacy visible', 'older activity'):
                            self.assertEqual(live.main(['shutdown', directory.name]), 0)
                            signalled.assert_called_once()
                        else:
                            with self.assertRaisesRegex((ValueError, OSError),
                                    'exact terminal evidence|exact idle request|turn sync failed|proof changed'
                                    '|prepared message is absent|absence proof unavailable'):
                                live.main(['shutdown', directory.name])
                            signalled.assert_not_called()
                    with self.assertRaisesRegex(ValueError, 'Uncertain native dispatch'):
                        live.send(directory, 'task', stage_id)
                    self.assertEqual(live.read(directory)['pending_dispatch'], turn.name)
                    self.assertEqual(json.loads((turn / 'receipt.json').read_text()), receipt)
                    self.assertEqual(live.read(directory)['current_result'], activity)
                    api.stage.assert_called_once()
                    api.dispatch.assert_called_once()
                    if outcome == 'lost response':
                        api.abort.assert_called_once_with('s')
                    else:
                        api.abort.assert_not_called()
                    api.message_absent.assert_not_called()
                    if outcome == 'lost response' or outcome.startswith('legacy'):
                        api.cancellation_unsent_snapshot.assert_not_called()
                    else:
                        api.cancellation_unsent_snapshot.assert_called_once_with('s', 'staged')
                        api.cancellation_snapshot.assert_not_called()
                    if outcome not in ('refused', 'lost response', 'legacy visible', 'older activity'):
                        self.assertFalse(live.read(directory)['stop_requested'])

    def test_orphan_shutdown_rechecks_exact_backend_and_owner_under_receipt_lock(self):
        for changed in ('native PID', 'native start ticks', 'owner PID', 'owner exit proof'):
            with self.subTest(changed=changed):
                live.update(self.directory, server_lifecycle='running', owner_pid=12, owner_start_ticks='100',
                            owner_pgid=12, native_server_pid=13, native_server_start_ticks='101', native_server_pgid=13)
                api = mock.Mock()

                def snapshot(*args):
                    if changed == 'native PID':
                        live.update(self.directory, native_server_pid=42)
                    elif changed == 'native start ticks':
                        live.update(self.directory, native_server_start_ticks='202')
                    elif changed == 'owner PID':
                        live.update(self.directory, owner_pid=43)
                    return {'session_id': 's', 'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                            'incomplete_reason': 'dispatched_without_execution', 'text': 'partial'}

                api.cancellation_snapshot.side_effect = snapshot
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'recorded_process_exited', side_effect=[True, changed != 'owner exit proof']),
                      mock.patch.object(live, 'signal_owned') as signal,
                      self.assertRaisesRegex(ValueError, 'Exact orphan backend or its confirmed request changed')):
                    live.main(['shutdown', self.directory.name, '--orphan'])
                signal.assert_not_called()
                self.assertIsNone(live.read(self.directory).get('current_result'))

    def test_orphan_shutdown_rejects_activity_during_or_after_the_idle_read(self):
        idle = {'session_id': 's', 'request_id': 'm', 'status': 'incomplete', 'native_status': 'idle',
                'incomplete_reason': 'idle_unfinished_assistant', 'text': 'partial',
                'observed_boot_id': 'boot', 'observation_started_at_ns': 25, 'observed_at_ns': 40}
        for started, observed, reject in ((10, 30, True), (10, 20, False),
                                          (10, 25, True), (41, 50, True)):
            with self.subTest(started=started, observed=observed):
                active = {**idle, 'status': 'running', 'native_status': 'busy',
                          'observation_started_at_ns': started, 'observed_at_ns': observed}
                live.update(self.directory, current_result=None, server_lifecycle='running',
                            owner_pid=12, owner_start_ticks='100', owner_pgid=12,
                            native_server_pid=13, native_server_start_ticks='101', native_server_pgid=13)
                api = mock.Mock()

                def during_idle_read(*_):
                    live.update(self.directory, current_result=active)
                    return idle

                api.cancellation_snapshot.side_effect = during_idle_read
                with (mock.patch.object(live, 'client', return_value=api),
                      mock.patch.object(live, 'recorded_process_exited', return_value=True),
                      mock.patch.object(live, 'native_process_exited', return_value=True),
                      mock.patch.object(live, 'signal_owned', return_value=True) as signal,
                      contextlib.redirect_stdout(io.StringIO())):
                    if reject:
                        with self.assertRaisesRegex(ValueError, 'activity was retained during or after'):
                            live.main(['shutdown', self.directory.name, '--orphan'])
                        signal.assert_not_called()
                    else:
                        self.assertEqual(live.main(['shutdown', self.directory.name, '--orphan']), 0)
                        signal.assert_called_once()
                self.assertEqual(live.read(self.directory)['current_result'], active if reject else idle)


if __name__ == '__main__':
    unittest.main()
