"""Recovery boundaries for a locally prepared initial native submission."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live
from native_transport import REQUEST_MARKER
import worker


class InitialDispatchRecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / ('a' * 32)
        self.directory.mkdir()
        self.metadata = self.directory / 'metadata.json'
        self.initial = {'session_id': 's', 'worktree': str(self.root),
                        'model': 'openai/example', 'reasoning': 'high',
                        'settings_sha256': 'initial-settings', 'server_lifecycle': 'running'}
        live.atomic(self.metadata, self.initial)
        self.task = 'test task'
        self.payload = {'agent': 'worker', 'variant': 'high', 'model': {'providerID': 'openai', 'modelID': 'example'},
                        'parts': [{'id': 'part', 'type': 'text', 'text': self.task,
                                   'metadata': {REQUEST_MARKER: 'new'}}]}
        self.proof = {'session_id': 's', 'request_id': 'new', 'status': 'queued', 'native_status': 'idle',
                      'current_user_request_observed': False, 'execution_observed': False, 'questions': []}
        self.api = mock.Mock()
        self.api.stage.return_value = ('new', self.payload)
        self.api.cancellation_unsent_snapshot.return_value = self.proof
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        mocks.enter_context(mock.patch.object(worker, 'STATE', self.root))
        mocks.enter_context(mock.patch.object(worker, 'validate_worktree'))
        mocks.enter_context(mock.patch.object(live, 'ensure_server'))
        mocks.enter_context(mock.patch.object(live, 'client', return_value=self.api))
        worker.credit_save(False, None)

    def send(self, task=None, key='initial'):
        return live.send(self.directory, self.task if task is None else task, key)

    def test_pre_adoption_failure_leaves_first_prompt_retriable_only_with_exact_idle_absence(self):
        atomic = live.atomic

        def fail_adoption(path, value):
            if path == self.metadata and value.get('pending_dispatch'):
                raise OSError('first adoption lost')
            return atomic(path, value)

        with (mock.patch.object(live, 'atomic', side_effect=fail_adoption),
              self.assertRaisesRegex(OSError, 'first adoption lost')):
            self.send()
        receipt_path, = self.directory.glob('turn-*/receipt.json')
        original = json.loads(receipt_path.read_text())
        self.assertEqual(original['staged_dispatch'],
                         {'payload': self.payload, 'previous': live.submission_cursor(self.initial)})
        self.assertEqual(live.read(self.directory), self.initial)
        with self.assertRaisesRegex(ValueError, 'different task'):
            self.send(task='replacement')
        with self.assertRaisesRegex(ValueError, 'receipt blocks new submissions'):
            self.send(key='other')
        self.api.cancellation_unsent_snapshot.assert_not_called()

        for changes in ({'current_user_request_observed': True}, {'native_status': 'busy'},
                        {'questions': ['pending']}, {'request_id': 'other'}, {'session_id': 'other'}):
            with self.subTest(changes=changes):
                self.api.cancellation_unsent_snapshot.return_value = {**self.proof, **changes}
                with self.assertRaisesRegex(ValueError, 'exact message absence'):
                    self.send()
                self.api.dispatch.assert_not_called()
                self.assertEqual(json.loads(receipt_path.read_text()), original)
                self.assertEqual(live.read(self.directory), self.initial)

        self.api.cancellation_unsent_snapshot.reset_mock(return_value=True)
        self.api.cancellation_unsent_snapshot.return_value = self.proof

        def check_before_dispatch(session, identifier, payload):
            meta = live.read(self.directory)
            self.assertEqual(meta['pending_dispatch'], receipt_path.parent.name)
            self.assertNotIn('dispatch_not_attempted', meta)
            self.assertNotIn('staged_dispatch', json.loads(receipt_path.read_text()))

        self.api.dispatch.side_effect = check_before_dispatch
        self.assertEqual(self.send()['request_id'], 'new')
        self.api.stage.assert_called_once_with('s', self.task, 'openai/example', 'high')
        self.api.snapshot.assert_not_called()
        self.api.message_absent.assert_not_called()
        self.api.cancellation_unsent_snapshot.assert_called_once_with('s', 'new')
        self.api.dispatch.assert_called_once_with('s', 'new', self.payload)
        self.assertEqual(json.loads(receipt_path.read_text())['dispatch_status'], 'confirmed')
        self.assertTrue(self.send()['already_submitted'])
        self.api.dispatch.assert_called_once()

    def test_already_adopted_cursor_fences_dispatch_even_if_proof_remains(self):
        atomic = live.atomic

        def fail_consumption(path, value):
            if path.name == 'receipt.json' and 'staged_dispatch' not in value:
                raise OSError('staged proof could not be consumed')
            return atomic(path, value)

        with (mock.patch.object(live, 'atomic', side_effect=fail_consumption),
              self.assertRaisesRegex(OSError, 'staged proof could not be consumed')):
            self.send()
        turn = live.read(self.directory)['pending_dispatch']
        receipt = json.loads((self.directory / turn / 'receipt.json').read_text())
        self.assertIn('staged_dispatch', receipt)
        self.assertEqual(live.read(self.directory)['current_request_id'], 'new')
        with (mock.patch.object(live, 'status'),
              self.assertRaisesRegex(ValueError, 'Uncertain native dispatch')):
            self.send()
        self.api.stage.assert_called_once_with('s', self.task, 'openai/example', 'high')
        self.api.dispatch.assert_not_called()
        self.api.cancellation_unsent_snapshot.assert_not_called()

    def test_pre_send_custody_allows_exact_shutdown_not_replay(self):
        atomic = live.atomic
        for index, failure in enumerate(('before receipt replacement', 'after receipt replacement',
                                         'sync after witness clear',
                                         'recovery after witness clear failed')):
            with self.subTest(failure=failure):
                # Keep each simulated interruption on its own run/turn.
                self.directory = self.root / f'{index:032x}'
                self.directory.mkdir(mode=0o700)
                self.metadata = self.directory / 'metadata.json'
                atomic(self.metadata, {**self.initial, 'owner_pid': 12, 'owner_start_ticks': '100', 'owner_pgid': 12,
                                       'native_server_pid': 13, 'native_server_start_ticks': '101',
                                       'native_server_pgid': 13})
                self.api.reset_mock()
                self.api.cancellation_unsent_snapshot.return_value = self.proof

                clear_failed = False

                def fail_pre_send(path, value):
                    nonlocal clear_failed
                    if path.name == 'receipt.json' and 'staged_dispatch' not in value:
                        if failure == 'before receipt replacement':
                            raise OSError(failure)
                        if failure == 'after receipt replacement':
                            atomic(path, value)
                            raise OSError(failure)
                    if (path == self.metadata and value.get('pending_dispatch')
                            and not value.get('dispatch_not_attempted')):
                        atomic(path, value)
                        clear_failed = True
                        raise OSError(failure)
                    if path == self.metadata and clear_failed and failure == 'recovery after witness clear failed':
                        raise OSError(failure)
                    return atomic(path, value)

                with mock.patch.object(live, 'atomic', side_effect=fail_pre_send), self.assertRaisesRegex(OSError, failure):
                    self.send()

                meta = live.read(self.directory)
                self.api.dispatch.assert_not_called()
                with mock.patch.object(live, 'status'):
                    for key in ('initial', 'other'):
                        with self.assertRaisesRegex(ValueError, 'Uncertain native dispatch'):
                            self.send(key=key)
                if failure == 'recovery after witness clear failed':
                    self.assertNotIn('dispatch_not_attempted', meta)
                    self.assertFalse(live.dispatch_proved_unsent(self.directory, meta))
                    self.api.cancellation_unsent_snapshot.assert_not_called()
                    continue

                self.assertEqual(meta['dispatch_not_attempted'], live.dispatch_start_identity(meta))
                self.assertTrue(live.dispatch_proved_unsent(self.directory, meta))

                def signal_owner(*args):
                    latest = live.read(self.directory)
                    self.assertTrue(latest['stop_requested'])
                    self.assertEqual(latest['pending_dispatch'], meta['pending_dispatch'])
                    atomic(self.metadata, {**latest, 'server_lifecycle': 'stopped',
                                           'owner_pid': None, 'native_server_pid': None})
                    return True

                with (mock.patch.object(live, 'signal_owned', side_effect=signal_owner) as signal,
                      redirect_stdout(io.StringIO())):
                    # Missing provenance is not the native absence result.
                    self.api.cancellation_unsent_snapshot.return_value = {
                        key: value for key, value in self.proof.items() if key != 'current_user_request_observed'}
                    with self.assertRaisesRegex(ValueError, 'fresh exact idle request'):
                        live.main(['shutdown', self.directory.name])
                    signal.assert_not_called()

                    def exchange_witness(*args):
                        live.update(self.directory, dispatch_not_attempted={**meta['dispatch_not_attempted'],
                                                                              'current_request_id': 'other'})
                        return self.proof

                    self.api.cancellation_unsent_snapshot.side_effect = exchange_witness
                    with self.assertRaisesRegex(ValueError, 'proof changed'):
                        live.main(['shutdown', self.directory.name])
                    signal.assert_not_called()
                    live.update(self.directory, dispatch_not_attempted=meta['dispatch_not_attempted'])
                    self.api.cancellation_unsent_snapshot.side_effect = None
                    self.api.cancellation_unsent_snapshot.return_value = self.proof
                    self.assertEqual(live.main(['shutdown', self.directory.name]), 0)
                signal.assert_called_once()
                self.api.dispatch.assert_not_called()
                self.api.abort.assert_not_called()
                self.assertEqual(live.read(self.directory)['pending_dispatch'], meta['pending_dispatch'])
