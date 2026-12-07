"""Exercise the final follow-up admission boundary with local durability faults."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import live_worker as live
from native_transport import REQUEST_MARKER
import worker


class SendPriorProjectionTest(unittest.TestCase):
    def test_adoption_repairs_prior_turn_or_preserves_same_id_retry(self):
        for fault in (None, 'text repair failed', 'directory sync failed', 'adoption failed', 'native became busy'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as path, ExitStack() as mocks:
                root = Path(path)
                directory = root / ('a' * 32)
                turn = directory / 'turn-one'
                turn.mkdir(parents=True)
                worktree = root / 'project'
                worktree.mkdir()
                status_path = turn / 'status.json'
                result_path = turn / 'result.txt'
                meta_path = directory / 'metadata.json'
                live.atomic(meta_path, {'backend': 'native-server', 'session_id': 's', 'current_request_id': 'old',
                                        'latest_turn': turn.name, 'worktree': str(worktree), 'model': 'openai/example',
                                        'reasoning': 'high', 'server_lifecycle': 'running'})
                prior = {'session_id': 's', 'request_id': 'old', 'status': 'incomplete', 'native_status': 'idle',
                         'incomplete_reason': 'idle_unfinished_assistant', 'text': 'saved partial result'}
                live.remember(directory, prior)
                late = {**prior, 'status': 'running', 'native_status': 'busy', 'text': 'not committed'}
                task = 'next task'
                payload = {'agent': 'worker', 'variant': 'high', 'model': {'providerID': 'openai', 'modelID': 'example'},
                           'parts': [{'id': 'part', 'type': 'text', 'text': task,
                                      'metadata': {REQUEST_MARKER: 'next'}}]}
                api = mock.Mock(**{'snapshot.return_value': prior})
                original_atomic = live.atomic
                original_text = worker.durable_text
                original_sync = worker.sync_directory

                stage_started = False

                def stage(*args):
                    nonlocal stage_started
                    stage_started = True
                    if fault == 'native became busy':
                        api.snapshot.return_value = late
                        return 'next', payload
                    if fault in ('directory sync failed', 'adoption failed'):
                        return 'next', payload

                    def fail_metadata(target, value):
                        if target == meta_path:
                            raise OSError('prior metadata commit failed')
                        return original_atomic(target, value)

                    with mock.patch.object(live, 'atomic', side_effect=fail_metadata):
                        with self.assertRaisesRegex(OSError, 'prior metadata commit failed'):
                            live.remember(directory, late)
                    self.assertEqual(live.read(directory)['current_result'], prior)
                    self.assertEqual(json.loads(status_path.read_text()), late)
                    self.assertEqual(result_path.read_text(), late['text'])
                    return 'next', payload

                def dispatch(*args):
                    self.assertEqual(json.loads(status_path.read_text()), api.snapshot.return_value)
                    self.assertEqual(result_path.read_text(), prior['text'])

                def fail_repair_text(target, value):
                    if stage_started and target == result_path and value == prior['text']:
                        raise OSError('prior text repair failed')
                    return original_text(target, value)

                def fail_prior_sync(target):
                    if stage_started and target == turn:
                        raise OSError('prior directory sync failed')
                    return original_sync(target)

                def fail_adoption(target, value):
                    if target == meta_path and value.get('pending_dispatch'):
                        raise OSError('follow-up adoption failed before replacement')
                    return original_atomic(target, value)

                api.stage.side_effect = stage
                api.dispatch.side_effect = dispatch
                mocks.enter_context(mock.patch.object(worker, 'STATE', root))
                mocks.enter_context(mock.patch.object(live, 'ensure_server'))
                mocks.enter_context(mock.patch.object(live, 'client', return_value=api))
                worker.credit_save(False, None)
                if fault is not None:
                    if fault == 'native became busy':
                        with self.assertRaisesRegex(ValueError, 'Prior request is still active'):
                            live.send(directory, task, 'key')
                        self.assertEqual(api.snapshot.call_args_list, [mock.call('s', 'old'), mock.call('s', 'old')])
                        api.snapshot.return_value = prior
                    elif fault == 'adoption failed':
                        with (mock.patch.object(live, 'atomic', side_effect=fail_adoption),
                              self.assertRaisesRegex(OSError, 'follow-up adoption failed before replacement')):
                            live.send(directory, task, 'key')
                    else:
                        method, failure = (('durable_text', fail_repair_text) if fault == 'text repair failed'
                                             else ('sync_directory', fail_prior_sync))
                        with (mock.patch.object(worker, method, side_effect=failure),
                              self.assertRaisesRegex(ValueError, f'native dispatch was not sent.*prior {fault}')):
                            live.send(directory, task, 'key')
                    receipt_path, = directory.glob('turn-*/receipt.json')
                    receipt = json.loads(receipt_path.read_text())
                    self.assertEqual(receipt['staged_dispatch']['payload'], payload)
                    self.assertEqual(live.read(directory)['current_request_id'], 'old')
                    api.dispatch.assert_not_called()
                    with self.assertRaisesRegex(ValueError, 'receipt blocks new submissions'):
                        live.send(directory, 'different next task', 'different-key')
                    self.assertEqual(json.loads(receipt_path.read_text()), receipt)
                    # Repairing local storage need not make the prior native result definitive.
                    api.cancellation_snapshot.return_value = prior
                    api.message_absent.return_value = False
                    with self.assertRaisesRegex(ValueError, 'exact prepared message is absent'):
                        live.send(directory, task, 'key')
                    api.dispatch.assert_not_called()
                    self.assertEqual(json.loads(receipt_path.read_text()), receipt)
                    api.message_absent.return_value = True
                    # An empty snapshot of the same provisional result must not erase
                    # retained partial text, but genuinely changed terminal evidence
                    # still blocks retry and leaves the prepared receipt intact.
                    api.cancellation_snapshot.return_value = {**prior, 'text': 'different partial'}
                    with self.assertRaisesRegex(ValueError, 'Prior request changed during staging'):
                        live.send(directory, task, 'key')
                    api.dispatch.assert_not_called()
                    self.assertEqual(json.loads(receipt_path.read_text()), receipt)
                    api.cancellation_snapshot.return_value = {**prior, 'text': ''}
                self.assertEqual(live.send(directory, task, 'key')['request_id'], 'next')
                api.stage.assert_called_once_with('s', task, 'openai/example', 'high')
                api.dispatch.assert_called_once_with('s', 'next', payload)
                receipt_path, = directory.glob('turn-*/receipt.json')
                self.assertNotIn('staged_dispatch', json.loads(receipt_path.read_text()))
