"""CLI and lifecycle around native OpenCode sessions; no agent/provider execution loop."""
import argparse
from contextlib import ExitStack, closing, contextmanager, nullcontext
import fcntl
import json
import hashlib
import re
import os
import queue
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.error import URLError
sys.path.insert(0, str(Path(__file__).resolve().parent))
import worker as batch
from native_transport import NativeClient, REQUEST_MARKER, boot_id, live_settings, local_observer_id, snapshot_due

ROOT = Path(__file__).resolve().parent
SHELL_PLUGIN = ROOT / 'command_environment.js'
TERMINAL = {'complete', 'incomplete', 'failed', 'interrupted'}
PROVISIONAL_IDLE_REASONS = {'idle_unfinished_assistant', 'idle_unanswered_continuation'}
SHUTDOWN_IDLE_SECONDS = 10
SHUTDOWN_EXIT_SECONDS = 10
TIMEOUT_RECEIPT_LOCK = 'timeout-receipt.lock'
WAIT_TIMEOUT_RECEIPT_SECONDS = 2
OBSERVATION_FIELDS = {'observation_started_at_ns', 'observed_at_ns', 'observed_boot_id',
                      'observed_local_issuer', 'current_user_request_observed', 'idle_unfinished_evidence'}
CONTROL_OVERRIDE_FIELDS = ('max_steps', 'max_output_tokens', 'context_window', 'model_output_limit', 'timeout', 'long_context')


class RequestAdvanced(Exception):
    pass


atomic = batch.save


@contextmanager
def locked(path, blocking=True, stopping=None):
    with path.open('a') as handle:
        if stopping is None:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        else:
            while not stopping.is_set():
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    stopping.wait(0.05)
            else:
                raise InterruptedError('Shutdown interrupted lock wait')
        yield


class TimeoutReceiptRetry:
    def __init__(self, directory):
        self.path = directory / TIMEOUT_RECEIPT_LOCK
        self.guard = ExitStack()
        self.evidence = None

    def prepare(self):
        # Reserve the inode before a timed request can run, without taking the claim.
        with self.path.open('a'):
            pass

    @contextmanager
    def attempt(self):
        # Arm under control.lock before the abort and keep the claim only for an unfinished receipt.
        try:
            self.guard.enter_context(locked(self.path, blocking=False))
        except OSError as error:
            yield error
            return
        try:
            yield
        finally:
            if self.evidence is None:
                self.close()

    def close(self):
        self.evidence = None
        self.guard.close()


def timeout_receipt_occupied(directory):
    try:
        with (directory / TIMEOUT_RECEIPT_LOCK).open('r') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        pass
    except BlockingIOError:
        return True
    return False


def require_timeout_receipt_settled(directory, *, shutdown_meta=None):
    # Caller holds control.lock. The owner needs it too, so never wait for this claim.
    if timeout_receipt_occupied(directory):
        if shutdown_meta is not None:
            with locked(directory / 'metadata.lock'):
                latest = read(directory)
                request = latest.get('current_request_id')
                cancellation = latest.get('request_cancellation') or {}
                cursor = ('session_id', 'current_request_id', 'latest_turn')
                if (all(latest.get(key) and latest[key] == shutdown_meta.get(key) for key in cursor)
                        and cancellation.get('request_id') == request and cancellation.get('timeout_seconds')
                        and not latest.get('pending_dispatch') and not latest.get('pending_timeout_cancellation')):
                    # A prior metadata replace may be visible before its directory sync.
                    try:
                        batch.sync_directory(directory)
                    except OSError as error:
                        raise ValueError(f'Could not verify durable timeout attribution for {request}; '
                                         f'shutdown abort was not sent: {error}') from error
                    return
        raise ValueError('The native owner is still saving a timeout receipt. Retry after it settles.')


def read(directory):
    return json.loads((directory / 'metadata.json').read_text())


def update(directory, **fields):
    with locked(directory / 'metadata.lock'):
        meta = read(directory)
        meta.update(fields)
        atomic(directory / 'metadata.json', meta)
        return meta



def process_stat(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19], fields[0]
    except (OSError, IndexError):
        return None


def process_identity(pid):
    stat = process_stat(pid)
    return stat[0] if stat else None


def signal_owned(meta, kind, signum):
    pid = meta.get(kind + '_pid')
    token = meta.get(kind + '_start_ticks')
    if not pid or not token:
        return False
    descriptor = None
    try:
        # pidfd pins the process across checks and prevents PID-reuse signalling races.
        descriptor = os.pidfd_open(pid)
        if process_identity(pid) != token or os.getpgid(pid) != meta.get(kind + '_pgid'):
            return False
        expected = str(ROOT / 'live_worker.py') if kind == 'owner' else str(batch.BINARY)
        if expected.encode() not in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0'):
            return False
        signal.pidfd_send_signal(descriptor, signum)
        return True
    except (OSError, AttributeError):
        return False  # Never fall back to an unchecked PID signal.
    finally:
        if descriptor is not None:
            os.close(descriptor)


def server_password(directory):
    password = (directory / 'server-auth').read_text()
    if not re.fullmatch(r'[A-Za-z0-9_-]{43}', password):
        raise ValueError('Invalid server authentication file; backend was not launched')
    return password


def owner_alive(meta):
    pid, ticks = meta.get('owner_pid'), meta.get('owner_start_ticks')
    return bool(pid and ticks and process_identity(pid) == ticks)


def provisional_idle_result(result):
    if result.get('status') != 'incomplete':
        return False
    reason = result.get('incomplete_reason')
    return (reason in PROVISIONAL_IDLE_REASONS
            or (reason == 'dispatched_without_execution' and result.get('error_attribution') != 'explicit_message_id'))


def provisional_partial_result(result):
    return provisional_idle_result(result) and bool(result.get('text'))


def preserve_provisional_partial_text(prior, result, session):
    if (prior.get('request_id') == result['request_id']
            and prior.get('session_id', session) == result.get('session_id', session)
            and provisional_partial_result(prior) and provisional_idle_result(result) and not result.get('text')):
        return {**result, 'text': prior['text']}
    return result


def definitive_result(result):
    return result.get('status') in TERMINAL and not provisional_idle_result(result)


def settled_deadline_result(result):
    # Older retained native receipts can omit native_status; live snapshots supply it.
    return (definitive_result(result) and result.get('native_status', 'idle') == 'idle'
            and not shutdown_work_active(result))


def older_observation(prior, result):
    return (prior.get('observed_boot_id') and prior.get('observed_boot_id') == result.get('observed_boot_id')
            and prior.get('observed_at_ns', 0) > result.get('observed_at_ns', 0))


def overlapping_observations(first, second):
    if not first.get('observed_boot_id') or first['observed_boot_id'] != second.get('observed_boot_id'):
        return False
    stamps = (first.get('observation_started_at_ns'), first.get('observed_at_ns'),
              second.get('observation_started_at_ns'), second.get('observed_at_ns'))
    if not all(isinstance(stamp, int) and stamp >= 0 for stamp in stamps):
        return False
    first_start, first_end, second_start, second_end = stamps
    return (first_start <= first_end and second_start <= second_end
            and max(first_start, second_start) <= min(first_end, second_end))


def strictly_later_idle_observation(active, idle, session):
    # Clock values establish authority only within one real boot or the
    # current trusted local observer. In particular two missing IDs do not.
    active_boot, idle_boot = active.get('observed_boot_id'), idle.get('observed_boot_id')
    if active_boot or idle_boot:
        if not isinstance(active_boot, str) or not active_boot or active_boot != idle_boot:
            return False
    else:
        issuer = local_observer_id()
        if (not issuer or active.get('observed_local_issuer') != issuer
                or idle.get('observed_local_issuer') != issuer
                or active.get('session_id') != session or idle.get('session_id') != session):
            return False
    active_end = active.get('observed_at_ns')
    active_start = active.get('observation_started_at_ns')
    if active_boot and active_start is None:
        # Older receipts in the same real boot recorded completion only.
        active_start = active_end
    stamps = (active_start, active_end, idle.get('observation_started_at_ns'), idle.get('observed_at_ns'))
    if not all(type(stamp) is int and stamp >= 0 for stamp in stamps):
        return False
    active_start, active_end, idle_start, idle_end = stamps
    return active_start <= active_end < idle_start <= idle_end


def active_result_blocks_idle(prior, idle, meta):
    session = meta.get('session_id')
    if (not session or prior.get('request_id') != idle.get('request_id')
            or prior.get('session_id', session) != session
            or not shutdown_work_active(prior) or shutdown_work_active(idle)
            or idle.get('native_status', 'idle') != 'idle'):
        return False
    return not strictly_later_idle_observation(prior, idle, session)


def result_outcome(result):
    return {key: value for key, value in result.items() if key not in OBSERVATION_FIELDS and key != 'session_id'}


def preserves_retained_interruption(prior, result, meta):
    request, session = meta.get('current_request_id'), meta.get('session_id')
    # Evidence quality applies across boots. Timestamp ordering still requires a shared boot.
    return (bool(request) and prior.get('request_id') == result.get('request_id') == request
            and prior.get('session_id', session) == result.get('session_id', session) == session
            and prior.get('status') == 'interrupted'
            and provisional_idle_result(result) and result.get('native_status') == 'idle'
            and not shutdown_work_active(result))


def idle_observation_overlaps_interruption(prior, result):
    # Only a qualified timeout retry can prefer exact interruption evidence over an overlapping idle read.
    if (result.get('status') != 'interrupted' or result.get('native_status') != 'idle' or shutdown_work_active(result)
            or definitive_result(prior) or prior.get('native_status') != 'idle' or shutdown_work_active(prior)
            or not all(result.get(field) and prior.get(field) == result[field]
                       for field in ('session_id', 'request_id', 'observed_boot_id'))):
        return False
    stamps = (prior.get('observation_started_at_ns'), result.get('observation_started_at_ns'),
              result.get('observed_at_ns'), prior.get('observed_at_ns'))
    return all(isinstance(stamp, int) for stamp in stamps) and stamps[0] < stamps[1] <= stamps[2] < stamps[3]


def reconcile_pending_timeout(meta, result):
    pending = meta.get('pending_timeout_cancellation')
    if (not pending or meta.get('pending_dispatch')
            or not (pending['request_id'] == meta.get('current_request_id') == result.get('request_id'))
            or result.get('session_id', meta.get('session_id')) != meta.get('session_id')
            or not settled_deadline_result(result)):
        return
    interrupted = result['status'] == 'interrupted'
    if interrupted and meta.get('manual_abort_uncertain') == pending['request_id']:
        return
    meta['pending_timeout_cancellation'] = None
    previous = meta.get('request_cancellation') or {}
    if interrupted and previous.get('request_id') != pending['request_id']:
        meta['request_cancellation'] = pending


def write_status_projection(turn, result, *, required=False, report_failure=False):
    try:
        atomic(turn / 'status.json', result)
    except OSError as error:
        if required:
            raise
        if report_failure:
            report_stop_receipt_failure('refresh the status file', error)
        # Metadata is authoritative; a later status read can repair this projection.


def timeout_active_observation(result):
    status = result.get('status')
    return ((status == 'needs_input' and bool(result.get('questions')))
            or (status in {'running', 'interrupted', 'failed'} and result.get('native_status') in {'busy', 'retry'}))


def timeout_active_conflicts_with_interruption(active, idle, meta):
    request, session = meta.get('current_request_id'), meta.get('session_id')
    if (not active or not request or not session
            or active.get('request_id') != request or idle.get('request_id') != request
            or active.get('session_id', session) != session or idle.get('session_id', session) != session
            or not timeout_active_observation(active)
            or idle.get('status') != 'interrupted' or not settled_deadline_result(idle)):
        return False
    # The finishing stamp is taken after the status read. Only a disjoint,
    # demonstrably later complete idle observation can supersede active work.
    active_boot, idle_boot = active.get('observed_boot_id'), idle.get('observed_boot_id')
    if not active_boot and not idle_boot and all(
            result.get('observed_at_ns') is None for result in (active, idle)):
        # Preserve legacy unstamped running→terminal settlement, but do not
        # discard an explicitly observed, still-busy interruption or failure.
        return active['status'] != 'running'
    if active_boot and idle_boot and active_boot != idle_boot:
        return idle_boot != boot_id()  # A fresh idle result can settle evidence from a previous boot.
    # Unlike boot UUIDs, the fallback is never authority across processes.
    # An old unbound observation still fences timeout attribution.
    issuer = local_observer_id()
    if (not active_boot and not idle_boot and issuer
            and active.get('observed_local_issuer') == idle.get('observed_local_issuer') == issuer
            and active.get('session_id') == idle.get('session_id') == session):
        stamps = (active.get('observation_started_at_ns'), active.get('observed_at_ns'),
                  idle.get('observation_started_at_ns'), idle.get('observed_at_ns'))
        if all(type(stamp) is int and stamp >= 0 for stamp in stamps):
            active_start, active_end, idle_start, idle_end = stamps
            return not (active_start <= active_end < idle_start <= idle_end)
    return overlapping_observations(active, idle) or not older_observation(idle, active)


def active_after_busy_timeout(active, retained, meta):
    # A busy interruption is not an idle receipt. Keep newer exact activity
    # visible without attributing the pending ACK to the request yet.
    return (active is not None
            and ((active.get('status') == 'needs_input' and active.get('questions'))
                 or (active.get('status') == 'running' and active.get('native_status') in {'busy', 'retry'}))
            and has_pending_timeout_receipt(meta) and unsettled_interruption(retained, meta)
            and retained.get('native_status') in {'busy', 'retry'}
            and newer_retained_observation(active, retained, meta))


def commit_retained_timeout(directory, meta, *, discard_pending=False, report_projection_failure=False,
                            active_observation=None):
    # Caller holds metadata.lock. The retained text has already been written.
    retained = meta.get('current_result') or {}
    conflict = timeout_active_conflicts_with_interruption(active_observation, retained, meta)
    session, request = meta.get('session_id'), meta.get('current_request_id')
    exact_active = (active_observation and session and request
                    and active_observation.get('session_id') == session
                    and active_observation.get('request_id') == request
                    and timeout_active_observation(active_observation))
    older_retained = (retained.get('request_id') == request and retained.get('session_id', session) == session
                      and not definitive_result(retained)
                      and ((retained.get('status') == 'queued' and not retained.get('observed_boot_id')
                            and retained.get('observed_at_ns') is None)
                           or older_observation(active_observation or {}, retained)))
    pending_ack = not discard_pending and has_pending_timeout_receipt(meta)
    ordered_active = pending_ack and exact_active and (
        not retained or older_retained or active_after_busy_timeout(active_observation, retained, meta))
    if ordered_active or (conflict and (not meta.get('pending_dispatch') or (pending_ack and exact_active))):
        # Persist active evidence atomically with the ACK, before projections.
        # This records activity, not acceptance: only the dispatch-confirmation
        # path can clear a provisional dispatch or let its ACK settle.
        persist_result(directory, meta, active_observation, report_projection_failure=True)
        return
    if not conflict and (not active_observation or active_observation['status'] != 'interrupted'
                         or older_observation(retained, active_observation)):
        reconcile_pending_timeout(meta, retained)
    if discard_pending:
        meta['pending_timeout_cancellation'] = None
    amended = with_timeout_diagnostic(retained, meta)
    if amended != retained:
        meta['current_result'] = amended
    atomic(directory / 'metadata.json', meta)
    if amended != retained:
        write_status_projection(directory / meta['latest_turn'], amended, report_failure=report_projection_failure)


def report_stop_receipt_failure(action, error):
    print(f'api-worker: Could not {action}: {error}. Inspect status for the retained result.', file=sys.stderr)


def recover_manual_dispatch(directory, meta, result):
    # Caller holds metadata.lock; only failure to write qualified evidence blocks settlement.
    turn = meta.get('pending_dispatch')
    if not turn:
        return
    request_id = meta.get('current_request_id')
    executed = (result.get('request_id') == request_id
                and result.get('status') == 'interrupted' and result.get('execution_observed'))
    try:
        receipt = json.loads((directory / turn / 'receipt.json').read_text())
    except (FileNotFoundError, ValueError):
        return
    except OSError:
        if executed:
            raise
        return
    if receipt.get('request_id') != request_id:
        return
    if receipt.get('dispatch_status') == 'confirmed':
        batch.sync_directory(directory / turn)
        meta['pending_dispatch'] = None
    elif executed:
        confirm_dispatch(directory, meta, request_id, 'native_execution', receipt=receipt)


def reconcile_timeout_before_manual_abort(directory, api, session, request_id):
    # Caller holds control.lock. Keep metadata.lock free during native observation.
    try:
        with locked(directory / 'metadata.lock'):
            meta = read(directory)
            pending = meta.get('pending_timeout_cancellation') or {}
            if meta.get('current_request_id') != request_id:
                raise ValueError('Current request changed')
            if pending.get('request_id') != request_id:
                return
            retained = meta.get('current_result') or {}
            recover_manual_dispatch(directory, meta, retained)
            definitive = (not meta.get('pending_dispatch') and retained.get('request_id') == request_id
                          and settled_deadline_result(retained))
            if definitive:
                commit_retained_timeout(directory, meta, report_projection_failure=True)
                return
            turn = meta.get('latest_turn')
        try:
            observed = api.cancellation_snapshot(session, request_id)
        except (OSError, ValueError) as error:
            report_stop_receipt_failure('observe the request before native abort', error)
            observed = {}
        # An observer can establish interruption while the pre-abort snapshot is in flight.
        with locked(directory / 'metadata.lock'):
            latest = read(directory)
            if (latest.get('current_request_id') != request_id or latest.get('session_id') != session
                    or latest.get('latest_turn') != turn):
                raise ValueError('Current request changed')
            pending = latest.get('pending_timeout_cancellation') or {}
            if pending.get('request_id') != request_id:
                return
            retained = latest.get('current_result') or {}
            if (observed.get('request_id') == request_id and observed.get('session_id', session) == session
                    and observed.get('status') == 'interrupted' and settled_deadline_result(observed)
                    and not timeout_active_conflicts_with_interruption(retained, observed, latest)):
                recover_manual_dispatch(directory, latest, observed)
                if not latest.get('pending_dispatch'):
                    if not older_observation(retained, observed):
                        persist_result(directory, latest, observed, report_projection_failure=True)
                        return
                    if retained.get('request_id') != request_id or not definitive_result(retained):
                        raise ValueError('The observed interruption conflicts with a newer active result')
            dispatch_was_pending = latest.get('pending_dispatch')
            recover_manual_dispatch(directory, latest, retained)
            if (dispatch_was_pending != latest.get('pending_dispatch')
                    or (retained.get('request_id') == request_id and definitive_result(retained))):
                active = (observed if timeout_active_conflicts_with_interruption(observed, retained, latest)
                          else None)
                commit_retained_timeout(directory, latest, report_projection_failure=True,
                                        active_observation=active)
    except (OSError, ValueError) as error:
        raise ValueError(f'Could not durably settle or clear prior timeout attribution for {request_id}; '
                         f'native abort was not sent: {error}') from error


def prepare_manual_abort(directory, session, saved):
    request_id = saved.get('current_request_id')

    def same_cursor(latest):
        return (latest.get('session_id') == session and latest.get('current_request_id') == request_id
                and latest.get('latest_turn') == saved.get('latest_turn'))

    def timeout_history(meta):
        cancellation = meta.get('request_cancellation') or {}
        pending = meta.get('pending_timeout_cancellation') or {}
        return (request_id and (meta.get('timeout_seconds') or pending.get('request_id') == request_id
                or meta.get('manual_abort_uncertain') == request_id
                or (cancellation.get('request_id') == request_id and cancellation.get('timeout_seconds'))))

    # control.lock excludes new deadline attempts and cursor changes. Observers can only settle existing evidence.
    observed = read(directory)
    if not same_cursor(observed):
        raise ValueError('Current request changed')
    if not (timeout_history(saved) or timeout_history(observed)):
        return False, None
    with locked(directory / 'metadata.lock'):
        latest = read(directory)
        if not same_cursor(latest):
            raise ValueError('Current request changed')
        previous = latest.get('request_cancellation') or {}
        pending = latest.get('pending_timeout_cancellation') or {}
        competing_deadline = pending if pending.get('request_id') == request_id else None
        if previous.get('request_id') != request_id and latest.get('manual_abort_uncertain') != request_id:
            # Keep unresolved deadline evidence while the marker prevents an observer from promoting it.
            marked = {**latest, 'manual_abort_uncertain': request_id}
            try:
                atomic(directory / 'metadata.json', marked)
            except OSError as error:
                try:
                    atomic(directory / 'metadata.json', latest)
                except OSError as rollback_error:
                    message = f'{error}; unable to durably roll back manual abort uncertainty: {rollback_error}'
                    # Rollback itself can replace the marker before failing its directory sync.
                    try:
                        atomic(directory / 'metadata.json', marked)
                    except OSError as preserve_error:
                        message += f'; unable to durably preserve the uncertainty marker: {preserve_error}'
                    raise ValueError(message) from error
                raise
            return True, competing_deadline
        batch.sync_directory(directory)
        return False, competing_deadline


def clear_manual_abort_uncertainty(directory, request_id, *, abort_not_sent=False, require_confirmed=False):
    with locked(directory / 'metadata.lock'):
        latest = read(directory)
        if (latest.get('current_request_id') == request_id == latest.get('manual_abort_uncertain')
                and not (require_confirmed and latest.get('pending_dispatch'))):
            try:
                amended = {**latest, 'manual_abort_uncertain': None}
                if not abort_not_sent:
                    # Evidence from either abort may explain an interruption retained during the POST.
                    retained = latest.get('current_result') or {}
                    session = latest.get('session_id')
                    pending = latest.get('pending_timeout_cancellation') or {}
                    if (pending.get('request_id') == request_id
                            or (retained.get('request_id') == request_id and retained.get('status') == 'interrupted'
                                and retained.get('session_id', session) == session)):
                        amended['manual_abort_uncertain'] = request_id
                commit_retained_timeout(directory, amended, report_projection_failure=True)
            except OSError:
                # A failed directory sync can leave the clear visible after replacement.
                atomic(directory / 'metadata.json', latest)
                raise


def connection_refused_before_send(error):
    # The native client connects directly to loopback with proxying and redirects disabled.
    return isinstance(error.reason if isinstance(error, URLError) else error, ConnectionRefusedError)


def cancel_request(directory, api, session, meta, timeout_seconds=None, *,
                   timeout_retry=None, busy_observation=None, question_observation=None):
    # Caller holds control.lock, which orders cancellation against send and shutdown.
    request_id = meta.get('current_request_id')
    manual = timeout_seconds is None
    pending = meta.get('pending_timeout_cancellation') or {}
    installed_uncertainty = False
    competing_at_abort = None
    if manual:
        if request_id and pending.get('request_id') == request_id:
            reconcile_timeout_before_manual_abort(directory, api, session, request_id)
        try:
            installed_uncertainty, competing_at_abort = prepare_manual_abort(directory, session, meta)
        except (OSError, ValueError) as error:
            raise ValueError(f'Could not verify durable timeout settlement; native abort was not sent: {error}') from error
    try:
        acknowledged = api.abort(session)
    except OSError as error:
        if installed_uncertainty and connection_refused_before_send(error):
            try:
                clear_manual_abort_uncertainty(directory, request_id, abort_not_sent=True)
            except (OSError, ValueError) as settlement_error:
                report_stop_receipt_failure('clear manual abort uncertainty after a refused connection', settlement_error)
        raise
    if acknowledged is not True or not request_id:
        return
    interrupted = None
    active_interruption = None
    # A positive response acknowledges the abort operation. Its effect needs request-tied evidence.
    try:
        observed = api.cancellation_snapshot(session, request_id)
    except (OSError, ValueError) as error:
        if manual:
            report_stop_receipt_failure('observe the request after the acknowledged native abort', error)
            return
    else:
        if observed.get('request_id') != request_id or observed.get('session_id', session) != session:
            return
        if observed.get('status') == 'interrupted' and (manual or settled_deadline_result(observed)):
            interrupted = observed
        elif (not manual and busy_observation and observed.get('status') == 'interrupted'
                and observed.get('native_status') in {'busy', 'retry'}):
            # The assistant stopped before the native runner did. Retain the ACK without attributing this result.
            active_interruption = observed
        elif not manual and observed.get('status') == 'running' and observed.get('native_status') in {'busy', 'retry'}:
            active_interruption = observed
            if not (busy_observation and busy_observation.get('execution_observed')):
                busy_observation = observed
        else:
            grace_only_idle = (provisional_idle_result(observed)
                and observed.get('incomplete_reason') == 'dispatched_without_execution'
                and observed.get('native_status') == 'idle' and observed.get('session_id') == session
                and not any(observed.get(field) for field in ('execution_observed', 'error', 'questions')))
            if manual:
                try:
                    if settled_deadline_result(observed):
                        remember(directory, observed, report_projection_failure=True)
                    elif installed_uncertainty and (observed.get('status') in {'running', 'queued'} or grace_only_idle):
                        clear_manual_abort_uncertainty(directory, request_id, require_confirmed=grace_only_idle)
                except (OSError, ValueError) as error:
                    report_stop_receipt_failure('settle the observed manual abort outcome', error)
            elif definitive_result(observed):
                remember(directory, observed)
            return
    pre_abort_activity = question_observation or busy_observation
    if not manual and pre_abort_activity:
        # Lack of a stronger post-abort result does not erase the exact
        # pre-abort activity. A question is not proof of busy execution.
        if interrupted is not None and timeout_active_conflicts_with_interruption(pre_abort_activity, interrupted, meta):
            interrupted = None
        if interrupted is None and active_interruption is None:
            active_interruption = pre_abort_activity
    busy_execution = bool(busy_observation and busy_observation.get('execution_observed'))
    if timeout_retry is not None and not manual and (
            interrupted is None or not meta.get('pending_dispatch') or busy_execution
            or interrupted.get('execution_observed')):
        timeout_retry.evidence = {'session_id': session, 'request_id': request_id,
                                  'turn': meta.get('latest_turn'), 'timeout_seconds': timeout_seconds,
                                  'result': interrupted, 'busy_execution': busy_execution}
        if active_interruption is not None:
            timeout_retry.evidence['active_interruption'] = active_interruption
    try:
        with locked(directory / 'metadata.lock'):
            latest = read(directory)
            if (latest.get('current_request_id') != request_id or latest.get('session_id') != session
                    or latest.get('latest_turn') != meta.get('latest_turn')):
                if timeout_retry is not None:
                    timeout_retry.evidence = None
                return
            previous = latest.get('request_cancellation') or {}
            if not manual and latest.get('manual_abort_uncertain') == request_id:
                if timeout_retry is not None:
                    timeout_retry.evidence = None
                return
            if timeout_retry is not None and timeout_retry.evidence:
                retained = latest.get('current_result') or {}
                active_supersedes_retained = active_interruption is not None and (
                    active_interruption['status'] == 'interrupted' or older_observation(active_interruption, retained)
                    or timeout_active_conflicts_with_interruption(active_interruption, retained, latest))
                if (not active_supersedes_retained and retained.get('request_id') == request_id
                        and retained.get('session_id', session) == session and retained.get('status') == 'interrupted' and settled_deadline_result(retained)
                        and (interrupted is None or older_observation(retained, interrupted))
                        and (not latest.get('pending_dispatch') or busy_execution or retained.get('execution_observed'))):
                    timeout_retry.evidence['result'] = retained
            if previous.get('request_id') != request_id:
                cancellation = {'request_id': request_id, 'timeout_seconds': timeout_seconds}
                if not manual:
                    if interrupted and busy_execution:
                        confirm_dispatch(directory, latest, request_id, 'native_execution')
                    latest['pending_timeout_cancellation'] = cancellation
                elif not competing_at_abort:
                    latest['request_cancellation'] = cancellation
                    if latest.get('manual_abort_uncertain') == request_id:
                        latest['manual_abort_uncertain'] = None
                elif (latest.get('pending_timeout_cancellation') != competing_at_abort
                        or latest.get('manual_abort_uncertain') != request_id):
                    retained = latest.get('current_result') or {}
                    if (retained.get('request_id') == request_id and retained.get('session_id', session) == session
                            and settled_deadline_result(retained) and older_observation(retained, interrupted)):
                        return
                    # A completed observer read may have cleared the marker during the manual POST.
                    latest['pending_timeout_cancellation'] = competing_at_abort
                    latest['manual_abort_uncertain'] = request_id
                    atomic(directory / 'metadata.json', latest)
                # An observer can retain the interruption while abort is in flight.
                if not manual or not competing_at_abort:
                    commit_retained_timeout(directory, latest, report_projection_failure=manual,
                                            active_observation=active_interruption)
        observed_result = interrupted or (active_interruption if active_interruption
                                          and active_interruption['status'] == 'interrupted' else None)
        result_settled = observed_result is None or remember(directory, observed_result, report_projection_failure=manual)
        if timeout_retry is not None and result_settled:
            timeout_retry.evidence = None
    except (OSError, ValueError) as error:
        if not manual:
            raise
        report_stop_receipt_failure('retain the result of the acknowledged native abort', error)


def retry_timeout_ack(directory, evidence):
    with locked(directory / 'metadata.lock'):
        meta = read(directory)
        request_id = evidence['request_id']
        previous = meta.get('request_cancellation') or {}
        if (request_id != meta.get('current_request_id') or evidence['session_id'] != meta.get('session_id')
                or evidence['turn'] != meta.get('latest_turn') or meta.get('manual_abort_uncertain') == request_id):
            return
        retained = meta.get('current_result') or {}
        if (retained.get('request_id') == request_id and settled_deadline_result(retained)
                and retained.get('status') != 'interrupted'):
            return
        if previous.get('request_id') == request_id:
            if previous.get('timeout_seconds'):
                batch.sync_directory(directory)
            return
        if meta.get('pending_dispatch'):
            if evidence.get('busy_execution') or (evidence.get('result') or {}).get('execution_observed'):
                confirm_dispatch(directory, meta, request_id, 'native_execution')
            else:
                try:
                    recover_confirmed_dispatch(directory, meta)
                except FileNotFoundError:
                    pass  # Keep the ACK provisional while dispatch evidence is absent.
        meta['pending_timeout_cancellation'] = {'request_id': request_id,
                                                'timeout_seconds': evidence['timeout_seconds']}
        commit_retained_timeout(directory, meta, active_observation=evidence.get('active_interruption'))


def invalidate_saved_timeout_interruption(evidence, active, meta):
    saved = evidence.get('result')
    if saved is not None:
        if not timeout_active_conflicts_with_interruption(active, saved, meta):
            return
        # The ACK is still usable; this previously observed idle result is not.
        evidence['busy_execution'] = bool(evidence.get('busy_execution') or saved.get('execution_observed'))
        evidence['result'] = None
    # The next durable retry can see an overlapping idle observation even if
    # the first confirmation failed and there was no result to invalidate.
    prior_active = evidence.get('active_interruption')
    if not prior_active or newer_retained_observation(active, prior_active, meta):
        evidence['active_interruption'] = active


def enforce_after_ack_receipt_failure(directory, api, session, meta, timeout_retry):
    evidence = timeout_retry.evidence
    request_id = evidence['request_id']
    previous = meta.get('request_cancellation') or {}
    if (meta.get('manual_abort_uncertain') == request_id
            or (previous.get('request_id') == request_id and not previous.get('timeout_seconds'))):
        return
    try:
        observed = api.cancellation_snapshot(session, request_id)
    except (OSError, ValueError):
        observed = {}
    if (observed.get('request_id') not in (None, request_id)
            or observed.get('session_id', session) != session):
        return
    if observed.get('request_id') is None:
        retained = read(directory).get('current_result') or {}
        exact = retained.get('request_id') == request_id and retained.get('session_id', session) == session
        if exact and shutdown_work_active(retained):
            invalidate_saved_timeout_interruption(evidence, retained, meta)
        if ((exact and shutdown_work_active(retained))
                or (not evidence.get('result') and not (exact and settled_deadline_result(retained)))):
            api.abort(session)  # Observation unavailable; retain only the original ACK as evidence.
        return
    if shutdown_work_active(observed):
        # The current assistant can be terminal while native work is still active.
        invalidate_saved_timeout_interruption(evidence, observed, meta)
        api.abort(session)
    elif observed.get('status') == 'interrupted' and settled_deadline_result(observed):
        if (not timeout_active_conflicts_with_interruption(evidence.get('active_interruption'), observed, meta)
                and (not meta.get('pending_dispatch') or observed.get('execution_observed') or evidence.get('busy_execution'))):
            evidence['result'] = observed
    elif settled_deadline_result(observed):
        timeout_retry.close()


def retry_deadline_evidence(directory, api, session, meta, timeout_retry):
    evidence = timeout_retry.evidence
    request_id = evidence['request_id']

    def remember_evidence():
        try:
            return remember(directory, evidence['result'], report_projection_failure=True, timeout_retry=evidence)
        except OSError:
            enforce_after_ack_receipt_failure(directory, api, session, meta, timeout_retry)
            raise

    if evidence['result'] is not None:
        if remember_evidence():
            timeout_retry.close()
            return False
        try:
            observed = api.cancellation_snapshot(session, request_id)
        except (OSError, ValueError):
            observed = {}
        if observed.get('request_id') == request_id and observed.get('session_id', session) == session:
            if shutdown_work_active(observed):
                invalidate_saved_timeout_interruption(evidence, observed, meta)
                api.abort(session)
                return True  # A new abort enforces the deadline, but proves no idle settlement.
            if settled_deadline_result(observed):
                if observed['status'] != 'interrupted':
                    timeout_retry.close()
                    return False
                if not timeout_active_conflicts_with_interruption(evidence.get('active_interruption'), observed, meta):
                    if evidence['result'].get('execution_observed'):
                        evidence['busy_execution'] = True
                    evidence['result'] = observed
                    if remember_evidence():
                        timeout_retry.close()
                        return False
    try:
        retry_timeout_ack(directory, evidence)
    except OSError:
        enforce_after_ack_receipt_failure(directory, api, session, meta, timeout_retry)
        raise
    timeout_retry.close()
    return False


def enforce_timeout(directory, api, session, stopping=None, *, timeout_retry=None):
    with locked(directory / 'control.lock', stopping=stopping):
        meta = read(directory)
        timeout = meta.get('timeout_seconds')
        request_id = meta.get('current_request_id')
        if timeout_retry is not None and timeout_retry.evidence:
            evidence = timeout_retry.evidence
            if (evidence['session_id'] == session == meta.get('session_id')
                    and evidence['request_id'] == request_id and evidence['turn'] == meta.get('latest_turn')):
                if retry_deadline_evidence(directory, api, session, meta, timeout_retry):
                    return
                meta = read(directory)
                retained = meta.get('current_result') or {}
                if not (retained.get('request_id') == request_id and retained.get('session_id', session) == session
                        and definitive_result(retained) and shutdown_work_active(retained)):
                    return
            else:
                timeout_retry.close()
        if not timeout or not request_id or time.time() - meta.get('submitted_at', time.time()) < timeout:
            return
        retained = meta.get('current_result') or {}
        # A provisional idle result can be superseded by resumed native work.
        if (retained.get('request_id') == request_id and retained.get('session_id', session) == session
                and settled_deadline_result(retained)):
            return
        try:
            current = api.cancellation_snapshot(session, request_id)
        except (OSError, ValueError):
            current = {}
        if (current.get('request_id') != request_id or current.get('session_id', session) != session
                or meta.get('session_id') != session):
            # Still enforce the deadline, but do not attribute an interruption
            # when native observation could not rule out earlier termination.
            api.abort(session)
            return
        if current.get('status') in TERMINAL:
            if not (settled_deadline_result(current) or (provisional_idle_result(current)
                    and current.get('native_status', 'idle') == 'idle' and not shutdown_work_active(current))):
                # A terminal assistant message can predate the abort. Enforce without assigning cause.
                api.abort(session)
            remember(directory, current)
            return
        if meta.get('manual_abort_uncertain') == request_id:
            api.abort(session)
            return
        busy = (current.get('status') == 'running' and current.get('native_status') in {'busy', 'retry'}
                and current.get('session_id', session) == session == meta.get('session_id'))
        question = current.get('status') == 'needs_input' and current.get('questions')
        with (timeout_retry.attempt() if timeout_retry is not None else nullcontext()) as claim_error:
            if claim_error is not None:
                report_stop_receipt_failure('hold the deadline receipt claim; attempting native abort without attribution',
                                            claim_error)
                api.abort(session)
                return
            cancel_request(directory, api, session, meta, timeout_seconds=timeout,
                           timeout_retry=timeout_retry,
                           busy_observation=current if busy else None,
                           question_observation=current if question else None)


def with_timeout_diagnostic(result, meta):
    cancellation = meta.get('request_cancellation') or {}
    timeout = cancellation.get('timeout_seconds')
    if (timeout and result.get('status') == 'interrupted' and not meta.get('pending_dispatch')
            and result.get('request_id') == cancellation.get('request_id') == meta.get('current_request_id')):
        return {**result, **batch.timeout_diagnostic(timeout)}
    return result


def client(directory, *, manual_abort=False):
    meta = read(directory)
    password = (directory / 'server-auth').read_text()
    api = NativeClient(meta['server_url'], password, meta['worktree'])
    try:
        configure_dispatch(directory, api, meta)
    except (OSError, ValueError) as error:
        if not manual_abort:
            raise
        report_stop_receipt_failure('load retained observation context before native abort', error)
    return api


def configure_dispatch(directory, api, meta):
    """Restore request-specific acknowledgement context for owners and late-attaching observers."""
    message, turn = meta.get('current_request_id'), meta.get('latest_turn')
    if message:
        api.restore_idle_evidence(meta['session_id'], message, meta.get('current_result') or {})
    if not message or not turn:
        return
    receipt = json.loads((directory / turn / 'receipt.json').read_text())
    if receipt.get('request_id') != message or receipt.get('dispatch_status') != 'confirmed':
        return
    acknowledged_at = receipt.get('dispatch_confirmed_at', meta.get('submitted_at'))
    if acknowledged_at is None:
        return
    observed = meta.get('session_error') or {}
    error = observed.get('error') if (observed.get('request_id') == message
        and observed.get('attribution') == 'explicit_message_id') else None
    api.note_dispatch(meta['session_id'], message, acknowledged_at, error)


def confirm_dispatch(directory, meta, message, proof, *, receipt=None):
    # Caller holds metadata.lock; only request-tied native evidence or HTTP ack qualifies.
    turn = meta.get('pending_dispatch')
    if not turn or meta.get('current_request_id') != message:
        return
    path = directory / turn / 'receipt.json'
    if receipt is None:
        receipt = json.loads(path.read_text())
    if receipt.get('request_id') != message:
        raise ValueError('Dispatch receipt identity mismatch; inspect retained state')
    atomic(path, {**receipt, 'dispatch_status': 'confirmed', 'dispatch_confirmation': proof,
                  'dispatch_confirmed_at': time.time()})
    meta['pending_dispatch'] = None


def recover_confirmed_dispatch(directory, meta):
    # Caller holds metadata.lock. Receipt acknowledgement can precede metadata.
    turn = meta.get('pending_dispatch')
    if not turn:
        return False
    receipt = json.loads((directory / turn / 'receipt.json').read_text())
    if receipt.get('dispatch_status') != 'confirmed' or receipt.get('request_id') != meta.get('current_request_id'):
        return False
    batch.sync_directory(directory / turn)
    meta['pending_dispatch'] = None
    return True


def read_pending_dispatch_receipt(directory, meta):
    turn = meta.get('pending_dispatch')
    if not turn or turn != meta.get('latest_turn'):
        return None
    try:
        receipt = json.loads((directory / turn / 'receipt.json').read_text())
    except (FileNotFoundError, ValueError):
        return None
    if (receipt.get('dispatch_status') == 'pending' and receipt.get('stage_status') == 'staged'
            and receipt.get('session_id') == meta.get('session_id')
            and receipt.get('request_id') == meta.get('current_request_id')):
        return receipt
    return None


def dispatch_start_identity(meta):
    return {key: meta.get(key) for key in ('session_id', 'current_request_id', 'pending_dispatch')}


def read_unsent_dispatch_receipt(directory, meta):
    receipt = read_pending_dispatch_receipt(directory, meta)
    if not receipt:
        return None
    delivery = receipt.get('dispatch_delivery')
    if delivery == 'refused_before_send' and 'staged_dispatch' not in receipt:
        return receipt
    if (delivery is None and receipt.get('dispatch_prepared_locally') is True
            and meta.get('dispatch_not_attempted') == dispatch_start_identity(meta)):
        return receipt
    return None


def dispatch_proved_unsent(directory, meta):
    return read_unsent_dispatch_receipt(directory, meta) is not None


def repair_terminal_projection(directory, meta, *, required=False, observed=None, for_controls=False,
                               metadata_locked=False, before_adoption=False):
    def repairable(saved, result):
        return definitive_result(result) or (provisional_partial_result(result)
                                             and (required or saved.get('server_lifecycle') == 'stopped'))

    refused = 'controls were not changed' if for_controls else (
        'native dispatch was not sent' if before_adoption else 'no task was staged')
    if not required and not repairable(meta, meta.get('current_result') or {}):
        return
    with (nullcontext() if metadata_locked else locked(directory / 'metadata.lock')):
        latest = read(directory)
        request = meta.get('current_request_id')
        turn_name = meta.get('latest_turn')
        if (latest.get('current_request_id') != request or latest.get('latest_turn') != turn_name
                or latest.get('session_id') != meta.get('session_id')):
            if required:
                raise ValueError(f'Prior request changed before timeout receipt verification; {refused}')
            return
        pending = latest.get('pending_timeout_cancellation') or {}
        if observed is not None and pending.get('request_id') == request:
            if latest.get('manual_abort_uncertain') == request:
                raise ValueError(f'Prior request {request} has unresolved timeout attribution; {refused}. '
                                 'Confirm backend shutdown or wait for idle reaping, then run cancel on the stopped '
                                 'worker before retrying. A live cancel does not clear competing abort evidence.')
            raise ValueError(f'Prior request {request} has unresolved timeout attribution; {refused}. '
                             'Wait for a definitive result or explicitly cancel to check and clear unresolved attribution. '
                             'Verify the prior request is terminal and idle, then retry.')
        retained = latest.get('current_result') or {}
        if (observed is not None and retained.get('request_id') == request
                and retained.get('session_id', latest.get('session_id')) != latest.get('session_id')):
            raise ValueError(f'Prior request {request} has a conflicting retained session; {refused}')
        if (observed is not None and retained.get('request_id') == request
                and retained.get('session_id', latest.get('session_id')) == latest.get('session_id')
                and (shutdown_work_active(retained) or (not provisional_idle_result(retained)
                    and not definitive_result(retained) and older_observation(retained, observed)))):
            raise ValueError(f'Prior request {request} has no authoritative terminal result; {refused}. '
                             'Newer native work was retained.')
        if retained.get('request_id') != request or not repairable(latest, retained):
            cancellation = latest.get('request_cancellation') or {}
            if observed is not None and (definitive_result(observed) or (
                    cancellation.get('request_id') == request and cancellation.get('timeout_seconds'))):
                raise ValueError(f'Prior request {request} has no authoritative terminal result; {refused}')
            return
        if observed is not None:
            expected = result_outcome(with_timeout_diagnostic(observed, latest))
            conflicting = definitive_result(observed) and any(
                retained.get(field) != value for field, value in expected.items())
            if conflicting or shutdown_work_active(retained):
                raise ValueError(f'Prior request {request} has a conflicting retained terminal result; {refused}')
        if not turn_name:
            if required:
                raise ValueError(f'Prior request {request} has no retained turn directory; {refused}')
            return
        decorated = with_timeout_diagnostic(retained, latest)
        if decorated != retained:
            if observed is not None:
                raise ValueError(f'Prior request {request} has no authoritative timeout result; {refused}. Inspect status and retry')
            return
        turn = directory / turn_name
        try:
            projection = json.loads((turn / 'status.json').read_text())
        except (OSError, ValueError):
            projection = None
        text = retained.get('text', '')
        try:
            text_matches = (turn / 'result.txt').read_bytes() == text.encode()
        except OSError:
            text_matches = False
        try:
            if projection != retained:
                write_status_projection(turn, retained, required=required)
            if not text_matches:
                batch.durable_text(turn / 'result.txt', text)
            if required and projection == retained and text_matches:
                # A previous replace may be visible even if its directory sync failed.
                batch.sync_directory(turn)
        except OSError as error:
            if required:
                receipt = 'timeout status' if retained.get('reason') == 'timeout' else f'{retained["status"]} result'
                raise ValueError(f'Could not retain {receipt} for prior request {request} in {turn_name}; '
                                 f'{refused}. Repair the turn receipt and retry: {error}') from error


def persist_result(directory, meta, result, *, report_projection_failure=False):
    # Caller holds metadata.lock. Timeout interruption receipts are authoritative before projections.
    reconcile_pending_timeout(meta, result)
    if (settled_deadline_result(result) and result.get('status') != 'interrupted' and not meta.get('pending_dispatch')
            and meta.get('manual_abort_uncertain') == result.get('request_id')):
        meta['manual_abort_uncertain'] = None
    decorated = with_timeout_diagnostic(result, meta)
    turn = directory / meta['latest_turn']
    metadata_first = report_projection_failure or (decorated is not result and settled_deadline_result(result))
    if decorated is result and not metadata_first:
        atomic(turn / 'status.json', result)
    if not metadata_first:
        batch.durable_text(turn / 'result.txt', decorated.get('text', ''))
    meta.update(status=decorated['status'], current_result=decorated)
    atomic(directory / 'metadata.json', meta)
    if metadata_first:
        try:
            batch.durable_text(turn / 'result.txt', decorated.get('text', ''))
        except OSError as error:
            if not report_projection_failure:
                raise
            report_stop_receipt_failure(f'refresh the {decorated["status"]} result text', error)
    if decorated is not result or metadata_first:
        write_status_projection(turn, decorated, report_failure=report_projection_failure)


def remember(directory, result, *, report_projection_failure=False, timeout_retry=None, shutdown_final=False,
             control_final=False):
    meta = read(directory)
    with locked(directory / 'metadata.lock'):
        meta = read(directory)
        if (not result.get('request_id') or result['request_id'] != meta.get('current_request_id')
                or result.get('session_id', meta.get('session_id')) != meta.get('session_id')):
            return bool(timeout_retry)
        prior = meta.get('current_result') or {}
        if (shutdown_final or control_final) and active_result_blocks_idle(prior, result, meta):
            if shutdown_final:
                raise ValueError('Native activity was retained during or after the final shutdown observation, '
                                 'or could not be ordered safely')
            raise ValueError('Native activity was retained; controls were not changed. '
                             'A fresh, provably later idle observation is required.')
        if preserves_retained_interruption(prior, result, meta):
            return False
        if timeout_retry:
            previous = meta.get('request_cancellation') or {}
            already_attributed = previous.get('request_id') == result['request_id']
            if (meta.get('session_id') != timeout_retry['session_id'] or meta.get('latest_turn') != timeout_retry['turn']
                    or meta.get('manual_abort_uncertain') == result['request_id']
                    or (already_attributed and not previous.get('timeout_seconds'))):
                return True
            if prior.get('request_id') == result['request_id']:
                if settled_deadline_result(prior) and prior.get('status') != 'interrupted':
                    return True
                if prior.get('status') == 'interrupted' and settled_deadline_result(prior) and older_observation(prior, result):
                    result = prior
        if timeout_active_conflicts_with_interruption(prior, result, meta):
            return False
        if timeout_retry and timeout_active_conflicts_with_interruption(timeout_retry.get('active_interruption'), result, meta):
            return False
        if older_observation(prior, result) and not (
                timeout_retry and idle_observation_overlaps_interruption(prior, result)):
            return False
        result = preserve_provisional_partial_text(prior, result, meta.get('session_id'))
        provisional = provisional_idle_result(prior)
        pending_question = result.get('status') == 'needs_input' and result.get('questions')
        resumed = (result.get('native_status') == 'busy' or result.get('status') == 'running'
                   or (prior.get('incomplete_reason') == 'dispatched_without_execution' and result.get('execution_observed')))
        if (prior.get('status') in TERMINAL and result.get('status') not in TERMINAL
                and not (provisional and (pending_question or resumed))
                and not active_after_busy_timeout(result, prior, meta)):
            if provisional:
                # Keep the terminal receipt, but replace/invalidate stability evidence
                # when a newer native observation shows changed output or activity.
                prior = dict(prior)
                prior.pop('idle_unfinished_evidence', None)
                if result.get('idle_unfinished_evidence'):
                    prior['idle_unfinished_evidence'] = result['idle_unfinished_evidence']
                prior.pop('observation_started_at_ns', None)
                # A retained terminal projection is not a fresh exact
                # observation by the issuer of these replacement timestamps.
                prior.pop('observed_local_issuer', None)
                for field in ('observation_started_at_ns', 'observed_at_ns', 'observed_boot_id'):
                    if field in result:
                        prior[field] = result[field]
                meta['current_result'] = prior
                atomic(directory / meta['latest_turn'] / 'status.json', prior)
                atomic(directory / 'metadata.json', meta)
            return
        if (result.get('execution_observed') or (timeout_retry and
                (timeout_retry.get('busy_execution') or timeout_retry['result'].get('execution_observed')))):
            confirm_dispatch(directory, meta, result['request_id'], 'native_execution')
        if timeout_retry:
            if meta.get('pending_dispatch'):
                try:
                    if not recover_confirmed_dispatch(directory, meta):
                        return False
                except FileNotFoundError:
                    return False
            if not already_attributed:
                meta['request_cancellation'] = {'request_id': result['request_id'],
                                                'timeout_seconds': timeout_retry['timeout_seconds']}
        persist_result(directory, meta, result, report_projection_failure=report_projection_failure)
    if result.get('error'):
        try:
            latch_request_error(directory, result['error'], result['request_id'])
        except (OSError, ValueError) as error:
            if not shutdown_final:
                raise
            # The authoritative result was already committed. The credit guard
            # keeps its own fail-closed behavior; the signal still requires the
            # exact saved outcome to pass signal_after_shutdown_result.
            report_stop_receipt_failure('update the shared credit guard after retaining the final result', error)
    return True


def latch_request_error(directory, error, request_id=None):
    """Latch each request/reason once, so retained failures cannot undo an owner reset."""
    reason = batch.exhaustion_reason(json.dumps({'type': 'error', 'error': error}))
    if not reason:
        return
    # Same order as dispatch: credit then metadata. Keep reset serialized until
    # the successful latch is durably attributed to its original request.
    with batch.credit_lock():
        with locked(directory / 'metadata.lock'):
            meta = read(directory)
            message = request_id or meta.get('current_request_id')
            if request_id and request_id != meta.get('current_request_id'):
                return
            identity = [meta.get('session_id'), message, reason]
            latched = meta.get('credit_latched_errors', [])
            if identity in latched:
                return
            batch.credit_latch(reason)
            meta['credit_latched_errors'] = [*latched, identity]
            atomic(directory / 'metadata.json', meta)


def observe(directory, event, record=False):
    if record:
        with (directory / 'native-events.jsonl').open('a') as output:
            output.write(json.dumps(event) + '\n')
    props = event.get('properties', {})
    error = props.get('error') or props.get('info', {}).get('error')
    if event.get('type') == 'session.error' and error:
        with locked(directory / 'metadata.lock'):
            meta = read(directory)
            message = meta.get('current_request_id')
            if message and props.get('sessionID') == meta.get('session_id') and props.get('messageID') == message:
                meta['session_error'] = {'request_id': message, 'error': error, 'attribution': 'explicit_message_id'}
                atomic(directory / 'metadata.json', meta)
    if error:
        latch_request_error(directory, error, props.get('messageID'))
    part = props.get('part', {})
    tokens = part.get('tokens')
    if part.get('type') == 'step-finish' and isinstance(tokens, dict):
        cache = tokens.get('cache') or {}
        count = tokens.get('input', 0) + cache.get('read', 0) + cache.get('write', 0)
        if count > 272000:
            update(directory, pricing_warning={'input_tokens': count, 'boundary': 272000,
                'message': 'Recorded input crossed the long-context pricing boundary; early compaction is best effort.'})


def checked_settings(directory, meta):
    """Reject interrupted control commits before either owner launch path."""
    settings = json.loads((directory / 'settings.json').read_text())
    if (meta.get('controls_pending') or (meta.get('settings_sha256')
            and meta['settings_sha256'] != settings_digest(settings))):
        raise ValueError('Interrupted control update; reapply explicit controls before restarting')
    return settings


def settings_digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def run_server(directory):
    """One tiny native-process owner, with SSE observation and terminal-only idle reaping."""
    os.umask(0o077)
    batch.private_dir(directory)
    batch.STATE = directory.parent
    with locked(directory / 'server.lock', blocking=False), closing(TimeoutReceiptRetry(directory)) as timeout_retry:
        meta = read(directory)
        settings = checked_settings(directory, meta)
        stopping = threading.Event()
        process = None
        def stop(_signum, _frame):
            stopping.set()
            if process and process.poll() is None:
                process.terminate()
        try:
            if meta.get('timeout_seconds'):
                timeout_retry.prepare()
            if meta.get('allow_commands'):
                if not SHELL_PLUGIN.is_file():
                    raise ValueError('Bundled shell environment hook is missing')
                # Bind the installed hook after checking the persisted settings digest.
                settings['plugin'] = [SHELL_PLUGIN.as_uri()]
            env = batch.environment(directory, settings, meta.get('output_override'))
            env.update(meta.get('command_environment', {}))
            env['OPENCODE_SERVER_PASSWORD'] = server_password(directory)
            env['OPENCODE_ENABLE_QUESTION_TOOL'] = 'true'
            if meta.get('allow_commands'):
                env['OPENCODE_PURE'] = 'false'  # Only the controlled shell.env hook in isolated config.
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            with (directory / 'native-server.log').open('ab') as log:
                offset = log.tell()
                process = subprocess.Popen([str(batch.BINARY), 'serve', '--hostname', '127.0.0.1', '--port', '0'],
                    cwd=meta['worktree'], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                # Popen exposes no per-child lifetime usage; owner-wide usage includes observers.
                update(directory, owner_pid=os.getpid(), owner_start_ticks=process_identity(os.getpid()), owner_pgid=os.getpgid(os.getpid()),
                    native_server_pid=process.pid, native_server_start_ticks=process_identity(process.pid), native_server_pgid=os.getpgid(process.pid),
                    native_server_lifetime_peak_rss_kib=None, server_lifecycle='starting')
                deadline = time.monotonic() + 20
                url = None
                while process.poll() is None and time.monotonic() < deadline and not stopping.is_set():
                    with (directory / 'native-server.log').open() as source:
                        source.seek(offset)
                        for line in source:
                            if line.startswith('opencode server listening on '):
                                url = line.strip().split(' on ', 1)[1]
                    if url:
                        break
                    time.sleep(0.05)
                if not url:
                    raise ValueError('Native server startup failed; inspect private native-server.log')
                update(directory, server_url=url)
                api = client(directory)
                session = meta.get('session_id') or api.create_session()
                current = update(directory, session_id=session, server_lifecycle='running')
                if current.get('stop_requested'):
                    stopping.set()
                idle_since = None
                last_snapshot = float('-inf')
                while process.poll() is None and not stopping.is_set():
                    try:
                        for event in owner_events(api, stopping):
                            if event.get('type') != 'observer.tick':
                                observe(directory, event, record=True)
                            meta = read(directory)
                            if meta.get('observer_state') != 'connected':
                                meta = update(directory, observer_state='connected')
                            if stopping.is_set():
                                break
                            if not snapshot_due(event, last_snapshot):
                                continue
                            message = meta.get('current_request_id')
                            configure_dispatch(directory, api, meta)
                            result = api.snapshot(session, message) if message else None
                            last_snapshot = time.monotonic()
                            idle_since = reconcile_owner_snapshot(directory, api, session, meta, result, idle_since,
                                                                  stopping, timeout_retry=timeout_retry)
                            if stopping.is_set():
                                break
                    except (OSError, ValueError):
                        if process.poll() is not None or stopping.is_set():
                            break
                        try:
                            update(directory, observer_state='degraded')
                        except (OSError, ValueError):
                            pass  # Diagnostics must not discard an in-memory ACK or stop native work.
                        # Reconcile retained native state after transport loss; never replay a prompt.
                        try:
                            enforce_timeout(directory, api, session, stopping=stopping, timeout_retry=timeout_retry)
                            latest = read(directory)
                            message = latest.get('current_request_id')
                            configure_dispatch(directory, api, latest)
                            result = api.snapshot(session, message) if message else None
                            idle_since = reconcile_owner_snapshot(directory, api, session, latest, result, idle_since,
                                                                  stopping, timeout_retry=timeout_retry)
                        except (OSError, ValueError):
                            pass  # Observation failure must not terminate healthy native work.
                        time.sleep(0.2)
        except Exception as error:
            update(directory, server_error=type(error).__name__)
        finally:
            if process:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            update(directory, server_lifecycle='stopped', owner_pid=None, native_server_pid=None)


def reconcile_owner_snapshot(directory, api, session, meta, result, idle_since, stopping, *, timeout_retry=None):
    """Apply successful observations identically for event and recovery paths."""
    message = meta.get('current_request_id')
    if result:
        remember(directory, result)
    idle = (api.request('GET', '/session/status').get(session, {'type': 'idle'})['type'] == 'idle'
            if result is None else result['status'] in TERMINAL and result.get('native_status') == 'idle')
    now = time.monotonic()
    idle_since = ((message, now) if idle_since is None or idle_since[0] != message else idle_since) if idle else None
    enforce_timeout(directory, api, session, stopping=stopping, timeout_retry=timeout_retry)
    if idle_since is not None and now - idle_since[1] >= (meta.get('idle_reap_seconds', 30) if message else 30):
        with locked(directory / 'control.lock', stopping=stopping):
            latest = read(directory)
            if latest.get('current_request_id') == message:
                confirmed = api.snapshot(session, message) if message else None
                confirmed_idle = (api.request('GET', '/session/status').get(session, {'type': 'idle'})['type'] == 'idle'
                                  if confirmed is None else idle_for_followup(confirmed))
                if confirmed_idle:
                    if confirmed is not None:
                        remember(directory, confirmed)
                    with locked(directory / 'metadata.lock'):
                        latest = read(directory)
                        retained = latest.get('current_result') or {}
                        # A rejected observation can leave either active work or
                        # stronger terminal evidence. Decide from durable state,
                        # and keep the proof and stop request under one lock.
                        if (latest.get('current_request_id') != message or latest.get('session_id') != session
                                or (message and
                                    (confirmed is None or retained.get('request_id') != message
                                     or retained.get('session_id', session) != session
                                     or retained.get('status') not in TERMINAL
                                     or retained.get('native_status', 'idle') != 'idle'
                                     or shutdown_work_active(retained)
                                     or (confirmed['status'] == 'interrupted' and settled_deadline_result(confirmed)
                                         and not settled_deadline_result(retained))))):
                            return None
                        latest['stop_requested'] = True
                        atomic(directory / 'metadata.json', latest)
                    stopping.set()
                else:
                    idle_since = None
    return idle_since


def owner_events(api, stopping, interval=1):
    """Keep the SSE subscription open while supplying independent reconciliation ticks."""
    pending = queue.Queue(maxsize=128)
    closed = threading.Event()

    def deliver(item):
        while not closed.is_set() and not stopping.is_set():
            try:
                pending.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def receive():
        try:
            # Longer than the native ten-second heartbeat, not the reconciliation interval.
            for event in api.events(timeout=15):
                if closed.is_set() or stopping.is_set():
                    break
                deliver((event, None))
        except Exception as error:
            deliver((None, error))
        finally:
            deliver((None, ConnectionError('Native event stream closed')))

    threading.Thread(target=receive, daemon=True).start()
    try:
        while not stopping.is_set():
            try:
                event, error = pending.get(timeout=interval)
            except queue.Empty:
                yield {'type': 'observer.tick'}
                continue
            if error:
                raise error
            yield event
    finally:
        closed.set()


def ensure_server(directory):
    meta = read(directory)
    if meta.get('server_lifecycle') == 'running':
        try:
            if client(directory).request('GET', '/global/health').get('healthy'):
                if not owner_alive(meta):
                    raise ValueError('Native backend has no live owner; inspect or shut it down before submitting')
                return
        except OSError:
            pass
    with locked(directory / 'launch.lock'):
        meta = read(directory)
        if meta.get('server_lifecycle') == 'running':
            try:
                if client(directory).request('GET', '/global/health').get('healthy'):
                    if not owner_alive(meta):
                        raise ValueError('Native backend has no live owner; inspect or shut it down before submitting')
                    return
            except OSError:
                pass
        try:
            with locked(directory / 'server.lock', blocking=False):
                pass
        except BlockingIOError:
            raise ValueError('Native owner is still active but unresponsive; no backend was replaced or task replayed') from None
        checked_settings(directory, meta)
        server_password(directory)
        update(directory, server_lifecycle='starting', server_error=None, stop_requested=False)
        with (directory / 'owner.log').open('ab') as log:
            subprocess.Popen([sys.executable, '-I', str(ROOT / 'live_worker.py'), '_serve', str(directory)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            meta = read(directory)
            if meta.get('server_lifecycle') == 'running':
                return
            if meta.get('server_error'):
                raise ValueError('Native backend failed; inspect private owner/server logs')
            time.sleep(0.05)
        raise ValueError('Native backend not ready; no task was replayed')


def prior_submission(directory, submission_id, fingerprint):
    if submission_id:
        for path in directory.glob('turn-*/receipt.json'):
            saved = json.loads(path.read_text())
            if saved.get('submission_id') == submission_id:
                if saved.get('task_sha256') != fingerprint:
                    raise ValueError('Submission ID already names a different task; nothing was replayed')
                if saved.get('stage_status') == 'pending':
                    raise ValueError('Prior submission has uncertain native staging; inspect the retained session before any explicit new task. Nothing was replayed.')
                if (saved.get('dispatch_status') == 'pending'
                        and not (saved.get('stage_status') == 'staged' and saved.get('dispatch_prepared_locally') is True
                                 and isinstance(saved.get('staged_dispatch'), dict))):
                    raise ValueError('Prior submission has uncertain native dispatch; inspect status. Nothing was redispatched.')
                return path, saved
    return None


def require_unblocked_staging(directory, meta, retry_path=None):
    if meta.get('pending_submission'):
        raise ValueError('Uncertain native staging blocks new submissions; inspect retained state')
    for path in directory.glob('turn-*/receipt.json'):
        if path == retry_path:
            continue
        receipt = json.loads(path.read_text())
        adopted = (meta.get('latest_turn') == path.parent.name
                   and meta.get('current_request_id') == receipt.get('request_id'))
        if receipt.get('stage_status') == 'pending' or (receipt.get('dispatch_status') == 'pending' and not adopted):
            raise ValueError('Uncertain native staging receipt blocks new submissions; inspect retained state')


def submission_cursor(meta):
    return {key: meta.get(key) for key in ('session_id', 'current_request_id', 'latest_turn', 'settings_sha256')}


def empty_submission_cursor(meta):
    return (meta.get('current_request_id') is None and meta.get('latest_turn') is None
            and meta.get('current_result') is None)


def staged_retry_payload(path, receipt, meta, task):
    staged = receipt['staged_dispatch']
    message = receipt.get('request_id')
    payload = staged.get('payload')
    provider, model_id = meta['model'].split('/', 1)
    if (receipt.get('dispatch_prepared_locally') is not True
            or not isinstance(message, str) or not message or message == meta.get('current_request_id')
            or receipt.get('session_id') != meta.get('session_id') or receipt.get('dispatch_delivery')
            or staged.get('previous') != submission_cursor(meta)
            or not (empty_submission_cursor(meta) or (meta.get('current_request_id') and meta.get('latest_turn')))
            or json.loads(path.read_text()) != receipt
            or (path.parent / 'task.txt').read_bytes() != task.encode()
            or not isinstance(payload, dict) or payload.keys() != {'agent', 'variant', 'model', 'parts'}
            or payload.get('agent') != 'worker'
            or payload.get('model') != {'providerID': provider, 'modelID': model_id}
            or payload.get('variant') != meta.get('reasoning')):
        raise ValueError('Staged retry proof does not match this worker and task; nothing was dispatched')
    parts = payload.get('parts')
    if (not isinstance(parts, list) or not parts or any(
            not isinstance(part, dict) or not isinstance(part.get('id'), str) or not part['id']
            or part.get('type') != 'text' or not isinstance(part.get('text'), str)
            or not isinstance(part.get('metadata'), dict) or part['metadata'].get(REQUEST_MARKER) != message
            for part in parts) or len({part['id'] for part in parts}) != len(parts)
            or ''.join(part['text'] for part in parts) != task):
        raise ValueError('Staged retry payload does not match the native task; nothing was dispatched')
    return payload


def idle_for_followup(result):
    return (result.get('status') in TERMINAL and result.get('native_status') == 'idle'
            and not shutdown_work_active(result))


def observe_staged_retry(api, session, prior_request, message):
    if prior_request is None:
        observed = api.cancellation_unsent_snapshot(session, message)
        if (observed.get('session_id') != session or observed.get('request_id') != message
                or observed.get('current_user_request_observed') is not False
                or observed.get('execution_observed') is not False
                or observed.get('native_status') != 'idle' or observed.get('status') != 'queued'
                or observed.get('questions') != []):
            raise ValueError('Initial staged retry requires exact message absence and an idle native session without questions')
        return None
    if api.message_absent(session, message) is not True:
        raise ValueError('Staged retry requires proof that the exact prepared message is absent from the native session')
    prior = api.cancellation_snapshot(session, prior_request)
    if (prior.get('request_id') != prior_request or prior.get('session_id') != session
            or not idle_for_followup(prior)):
        raise ValueError('Staged retry requires an idle terminal observation for the exact prior request')
    return prior


def require_known_dispatch(directory):
    if read(directory).get('pending_dispatch'):
        status(directory)  # Read-only reconciliation against this exact native request.
        if read(directory).get('pending_dispatch'):
            raise ValueError('Uncertain native dispatch; inspect retained status before any new submission. Nothing was redispatched.')


def send(directory, task, submission_id=None, controls=None):
    # All entry points serialize controls and admission before acquiring existing locks.
    with locked(directory / 'submission.lock'):
        if not task.strip():
            raise ValueError('Task file is empty')
        require_known_dispatch(directory)
        fingerprint = hashlib.sha256(task.encode()).hexdigest()
        prior = prior_submission(directory, submission_id or fingerprint, fingerprint)
        if prior:
            _, saved = prior
            if saved.get('dispatch_status') != 'pending':
                receipt = {key: value for key, value in saved.items() if key != 'staged_dispatch'}
                return {**receipt, 'run_id': directory.name, 'already_submitted': True}
            if any(getattr(controls, field, None) is not None for field in CONTROL_OVERRIDE_FIELDS):
                raise ValueError('Retry the staged submission with its original task and ID and omit control overrides')
            return _send(directory, task, submission_id, staged=prior)
        if controls is not None:
            require_unblocked_staging(directory, read(directory))
            configure_idle(directory, controls)
        return _send(directory, task, submission_id)


def _send(directory, task, submission_id=None, *, staged=None):
    if not task.strip():
        raise ValueError('Task file is empty')
    require_known_dispatch(directory)
    fingerprint = hashlib.sha256(task.encode()).hexdigest()
    submission_id = submission_id or fingerprint
    retry_path, retry_receipt = staged or (None, None)
    initial = read(directory)
    require_unblocked_staging(directory, initial, retry_path=retry_path)
    if retry_path:
        staged_retry_payload(retry_path, retry_receipt, initial, task)
    with batch.credit_lock():
        batch.credit_preflight()
    batch.validate_worktree(read(directory)['worktree'])
    ensure_server(directory)
    with locked(directory / 'control.lock'):
        require_timeout_receipt_settled(directory)
        meta = read(directory)
        if meta.get('pending_dispatch') or meta.get('pending_submission'):
            raise ValueError('Uncertain native submission blocks new tasks; inspect retained state. Nothing was redispatched.')
        if meta.get('stop_requested'):
            raise ValueError('Native backend is stopping; no task was staged. Retry explicitly after shutdown completes')
        require_unblocked_staging(directory, meta, retry_path=retry_path)
        batch.validate_worktree(meta['worktree'])
        api = client(directory)
        current = None
        if meta.get('current_request_id'):
            has_pending_timeout = meta.get('pending_timeout_cancellation')
            retained = meta.get('current_result') or {}
            if has_pending_timeout or definitive_result(retained) or provisional_partial_result(retained):
                repair_terminal_projection(directory, meta, required=True)
            current = api.snapshot(meta['session_id'], meta['current_request_id'])
            remember(directory, current)
            if (current.get('request_id') != meta['current_request_id']
                    or current.get('session_id', meta['session_id']) != meta['session_id']
                    or not idle_for_followup(current)):
                raise ValueError('Prior request is still active; wait or cancel before a distinct submission')
        if retry_path:
            staged_retry_payload(retry_path, retry_receipt, meta, task)
            message = retry_receipt['request_id']
            turn = retry_path.parent
        else:
            turn = directory / ('turn-' + uuid.uuid4().hex)
        receipt_path = turn / 'receipt.json'
        with batch.credit_lock():
            batch.credit_preflight()
            with locked(directory / 'metadata.lock'):
                if current is not None:
                    repair_terminal_projection(directory, meta, required=True, observed=current, metadata_locked=True)
                prior_result = read(directory).get('current_result') or {}
                prior_outcome = result_outcome(prior_result)
                if retry_path:
                    batch.sync_directory(turn)
                else:
                    batch.private_dir(turn)
                    batch.durable_text(turn / 'task.txt', task)
            fresh_prior = None
            if retry_path:
                receipt = retry_receipt
                # Keep network reads outside metadata.lock and after the local durability work.
                fresh_prior = observe_staged_retry(api, meta['session_id'], meta.get('current_request_id'), message)
            else:
                message, payload = api.stage(meta['session_id'], task, meta['model'], meta['reasoning'])
                receipt = {'request_id': message, 'session_id': meta['session_id'], 'submission_id': submission_id,
                           'task_sha256': fingerprint, 'stage_status': 'staged', 'dispatch_status': 'pending',
                           'dispatch_prepared_locally': True,
                           'staged_dispatch': {'payload': payload, 'previous': submission_cursor(meta)}}
                atomic(receipt_path, receipt)
                if current is not None:
                    # The staged receipt is durable, but native activity may have
                    # changed without updating the retained result. Read again
                    # before adoption and leave the staged receipt on refusal.
                    fresh_prior = api.snapshot(meta['session_id'], meta['current_request_id'])
                    if (fresh_prior.get('request_id') != meta['current_request_id']
                            or fresh_prior.get('session_id', meta['session_id']) != meta['session_id']
                            or not idle_for_followup(fresh_prior)):
                        raise ValueError('Prior request is still active; wait or cancel before a distinct submission')
            if fresh_prior is not None:
                fresh_prior = preserve_provisional_partial_text(prior_result, fresh_prior, meta['session_id'])
            with locked(directory / 'metadata.lock'):
                latest = read(directory)
                retained = latest.get('current_result') or {}
                pending_timeout = latest.get('pending_timeout_cancellation') or {}
                if (submission_cursor(latest) != submission_cursor(meta) or latest.get('pending_dispatch')
                        or latest.get('pending_submission') or latest.get('stop_requested')
                        or (current is not None and pending_timeout.get('request_id') == meta['current_request_id'])
                        or shutdown_work_active(retained)
                        or retained.get('session_id', meta['session_id']) != meta['session_id']
                        or result_outcome(retained) != prior_outcome
                        or (fresh_prior is not None
                            # First admission preserves a definitive interruption when the
                            # same request has only a provisional idle observation.
                            and not preserves_retained_interruption(retained, fresh_prior, latest)
                            and result_outcome(with_timeout_diagnostic(fresh_prior, latest)) != prior_outcome)):
                    raise ValueError('Prior request changed during staging; native dispatch was not sent. '
                                     'Retry the same task and submission ID only when the prior request is idle and its retained outcome still matches or a provisional idle observation preserves its interruption. '
                                     'If native reports a different definitive outcome, leave the submission held for owner inspection.')
                if current is not None:
                    # Staging ran outside metadata.lock. An observer may have updated the
                    # prior projections without making them durable. Recheck and sync before
                    # consuming the staged proof, even if both files still match.
                    repair_terminal_projection(directory, latest, required=True, metadata_locked=True,
                                               before_adoption=True)
                if retry_path:
                    payload = staged_retry_payload(retry_path, retry_receipt, latest, task)
                consumed_receipt = {key: value for key, value in receipt.items() if key != 'staged_dispatch'}
                latest.update(current_request_id=message, latest_turn=turn.name, submitted_at=time.time(),
                    current_result=None, request_cancellation=None, session_error=None,
                    pending_timeout_cancellation=None, manual_abort_uncertain=None,
                    pending_submission=None, pending_dispatch=turn.name, status='queued')
                # Adopt and explicitly retain pre-send custody before changing
                # the separate receipt. This witness permits only verified
                # shutdown; the pending cursor still fences every replay.
                latest['dispatch_not_attempted'] = dispatch_start_identity(latest)
                atomic(directory / 'metadata.json', latest)
                atomic(receipt_path, consumed_receipt)
                # Durably remove the witness under the same lock before POST.
                # If replacement succeeded but its sync failed, no POST has
                # been attempted. Restore only that exact pre-send witness.
                dispatching = {**latest}
                del dispatching['dispatch_not_attempted']
                try:
                    atomic(directory / 'metadata.json', dispatching)
                except OSError:
                    atomic(directory / 'metadata.json', latest)
                    raise
            try:
                api.dispatch(meta['session_id'], message, payload)
            except OSError as error:
                if connection_refused_before_send(error):
                    with locked(directory / 'metadata.lock'):
                        latest = read(directory)
                        receipt = read_pending_dispatch_receipt(directory, latest)
                        if (receipt and latest['pending_dispatch'] == turn.name
                                and receipt['request_id'] == message):
                            atomic(turn / 'receipt.json', {**receipt, 'dispatch_delivery': 'refused_before_send'})
                    raise ValueError(f'Worker {directory.name} native dispatch connection was refused before sending. '
                                     'The staged request is retained. Use shutdown to stop a verified idle backend; '
                                     'nothing was redispatched.') from error
                raise ValueError(f'Worker {directory.name} retained an uncertain native dispatch; inspect status. Nothing was redispatched.') from None
            with locked(directory / 'metadata.lock'):
                latest = read(directory)
                confirm_dispatch(directory, latest, message, 'native_acknowledgement')
                commit_retained_timeout(directory, latest)
        return {'run_id': directory.name, 'session_id': meta['session_id'], 'request_id': message, 'status': 'queued'}


def status(directory):
    meta = read(directory)
    if meta.get('pending_dispatch'):
        with locked(directory / 'metadata.lock'):
            meta = read(directory)
            if recover_confirmed_dispatch(directory, meta):
                commit_retained_timeout(directory, meta)
    if meta.get('pending_submission') or not meta.get('current_request_id'):
        return {'run_id': directory.name, 'status': 'incomplete', 'native_status': 'unknown',
                'server_lifecycle': meta.get('server_lifecycle'), 'pending_submission': meta.get('pending_submission'),
                'failure_reason': 'pending_submission' if meta.get('pending_submission') else 'no_accepted_request',
                'message': 'Native staging is uncertain or no accepted request is recorded; inspect retained staging before any explicit new submission'}
    if meta.get('server_lifecycle') == 'running':
        try:
            result = client(directory).snapshot(meta['session_id'], meta.get('current_request_id'))
            remember(directory, result)
            result = read(directory).get('current_result') or result
        except OSError:
            result = read(directory).get('current_result')
            if not result or result['status'] not in TERMINAL:
                if not meta.get('pending_dispatch'):
                    raise ValueError('Native transport unavailable; inspect partial state before an explicit follow-up')
                result = result or {}
    else:
        result = meta.get('current_result') or {'request_id': meta['current_request_id']}
        if result.get('execution_observed') and result.get('request_id') == meta.get('current_request_id'):
            if meta.get('pending_dispatch') or not (definitive_result(result) or provisional_idle_result(result)):
                remember(directory, result, report_projection_failure=definitive_result(result))
            elif result.get('error'):
                try:
                    latch_request_error(directory, result['error'], result['request_id'])
                except (OSError, ValueError) as error:
                    if meta.get('server_lifecycle') != 'stopped' or not definitive_result(result):
                        raise
                    report_stop_receipt_failure('update the shared credit guard for the retained stopped result', error)
        if result.get('status') not in TERMINAL:
            result = {**result, 'status': 'failed', 'native_status': 'unknown',
                'failure_reason': 'backend_stopped_without_terminal_receipt',
                'message': 'Native termination outcome is unknown; partial text/side effects are retained. Inspect before an explicit follow-up; nothing was replayed.'}
    latest = read(directory)
    repair_terminal_projection(directory, latest)
    if preserves_retained_interruption(latest.get('current_result') or {}, result, latest):
        result = latest['current_result']
    elif result.get('request_id') != latest.get('current_request_id'):
        # Never relabel an older observation as a newly admitted request.
        result = latest.get('current_result') or {}
        if result.get('request_id') != latest.get('current_request_id'):
            result = {'request_id': latest.get('current_request_id'), 'status': 'incomplete',
                      'failure_reason': 'request_advanced', 'text': ''}
    if latest.get('pending_dispatch'):
        result = {**result, 'status': 'incomplete', 'request_id': latest.get('current_request_id'),
                  'failure_reason': 'dispatch_unconfirmed', 'dispatch_status': 'pending',
                  'pending_dispatch': latest['pending_dispatch'],
                  'message': 'Native dispatch acceptance is unknown; inspect retained state. No automatic redispatch occurs.'}
    # Older receipts inferred ownership from session identity alone. Keep their raw
    # diagnostic, but never expose it as a qualified request error on late attachment.
    if (result.get('incomplete_reason') == 'dispatched_without_execution' and result.get('error')
            and result.get('error_attribution') != 'explicit_message_id'):
        result = {**result, 'unattributed_session_error': result['error']}
        result.pop('error')
    result = with_timeout_diagnostic(result, latest)
    return {**result, 'run_id': directory.name, 'server_lifecycle': read(directory).get('server_lifecycle'),
            'native_server_lifetime_peak_rss_kib': read(directory).get('native_server_lifetime_peak_rss_kib'),
            'pricing_warning': read(directory).get('pricing_warning')}


def newer_retained_observation(retained, observed, meta):
    session = meta.get('session_id')
    return (retained.get('request_id') == observed.get('request_id') == meta.get('current_request_id')
            and retained.get('session_id', session) == observed.get('session_id', session) == session
            and older_observation(retained, observed))


@contextmanager
def wait_result_control(directory, deadline):
    with ExitStack() as stack:
        if deadline is None:
            stack.enter_context(locked(directory / 'control.lock'))
        else:
            while True:
                # Even at expiry, read an already settled receipt if the
                # lock is free, without beginning another wait.
                try:
                    stack.enter_context(locked(directory / 'control.lock', blocking=False))
                    break
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        yield False
                        return
                    time.sleep(min(0.05, remaining))
        yield True


def wait_result(directory, result, request_id, *, receipt_deadline=None):
    # Linearize the returned cursor against send's existing control lock.
    # Never hold it while observing native network/event activity.
    if (result.get('status') == 'interrupted' and result.get('reason') != 'timeout'
            and receipt_deadline is None):
        receipt_deadline = time.monotonic() + WAIT_TIMEOUT_RECEIPT_SECONDS
    with wait_result_control(directory, receipt_deadline) as acquired:
        if not acquired:
            # An atomic snapshot can prove supersession or a newer exact
            # returnable outcome, but only a locked read can qualify a new timeout cause.
            latest = read(directory)
            if latest.get('current_request_id') != request_id:
                return {**superseded_wait_result(request_id, latest), 'run_id': directory.name,
                        'pricing_warning': latest.get('pricing_warning')}
            outcome = newer_wait_outcome(result, latest)
            if outcome is not None:
                return {**outcome, 'run_id': directory.name, 'pricing_warning': latest.get('pricing_warning')}
            unresolved = {} if result.get('reason') == 'timeout' else {'timeout_attribution_unresolved': True}
            return {**result, **unresolved, 'run_id': directory.name,
                    'pricing_warning': result.get('pricing_warning')}
        meta = read(directory)
        if meta.get('current_request_id') == request_id:
            retained = meta.get('current_result') or {}
            keep_interruption = (not meta.get('pending_dispatch')
                                 and preserves_retained_interruption(result, retained, meta))
            if (not keep_interruption and retained.get('status') == 'failed'
                    and shutdown_work_active(retained)
                    and newer_retained_observation(retained, result, meta)
                    and unsettled_interruption(result, meta)):
                # An active failure is not a settled native result. Protect the
                # same bounded receipt grace before and after the first poll.
                keep_interruption = has_pending_timeout_receipt(meta) or timeout_receipt_occupied(directory)
            if (retained.get('request_id') == request_id
                    and not keep_interruption
                    and (newer_retained_observation(retained, result, meta)
                         or retained_activity_supersedes_interruption(retained, result, meta)
                         or (retained.get('status') in TERMINAL
                             and result.get('status') not in TERMINAL)
                         or (not meta.get('pending_dispatch')
                             and preserves_retained_interruption(retained, result, meta)))):
                result = retained
        await_receipt = (meta.get('current_request_id') == request_id and unsettled_interruption(result, meta)
                         and (has_pending_timeout_receipt(meta) or timeout_receipt_occupied(directory)))
        if await_receipt and receipt_deadline is not None and time.monotonic() >= receipt_deadline:
            # The final nonblocking lock attempt already ran. Do not poll or
            # acquire the lock again just to repeat this retained observation.
            result = {**result, 'timeout_attribution_unresolved': True}
            await_receipt = False
    if await_receipt:
        result, meta = await_timeout_receipt(directory, result, meta, deadline=receipt_deadline)
    elif meta.get('current_request_id') != request_id:
        result = superseded_wait_result(request_id, meta)
    result = with_timeout_diagnostic(result, meta)
    return {**result, 'run_id': directory.name, 'pricing_warning': meta.get('pricing_warning')}


def superseded_wait_result(request_id, meta):
    return {'status': 'superseded', 'request_id': request_id, 'next_request_id': meta.get('current_request_id')}


def unsettled_interruption(result, meta):
    request = meta.get('current_request_id')
    cancellation = meta.get('request_cancellation') or {}
    return (request and result.get('request_id') == request and result.get('status') == 'interrupted'
            and result.get('session_id', meta.get('session_id')) == meta.get('session_id')
            and not meta.get('pending_dispatch') and cancellation.get('request_id') != request
            and (meta.get('manual_abort_uncertain') != request or has_pending_timeout_receipt(meta)))


def has_pending_timeout_receipt(meta):
    pending = meta.get('pending_timeout_cancellation') or {}
    return bool(pending.get('timeout_seconds') and pending.get('request_id') == meta.get('current_request_id'))


def await_timeout_receipt(directory, result, saved, *, deadline=None):
    # The owner must be able to take control.lock. Neither a busy control lock nor
    # an occupied receipt claim can extend this receipt-only grace period.
    cursor = ('session_id', 'current_request_id', 'latest_turn')
    if deadline is None:
        deadline = time.monotonic() + WAIT_TIMEOUT_RECEIPT_SECONDS
    saw_pending = has_pending_timeout_receipt(saved)
    while True:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(0.05, remaining))
        expired = time.monotonic() >= deadline
        try:
            with locked(directory / 'control.lock', blocking=False):
                latest = read(directory)
                if any(latest.get(key) != saved.get(key) for key in cursor):
                    break
                result = newer_receipt_grace_result(result, latest) or result
                pending = has_pending_timeout_receipt(latest)
                saw_pending = saw_pending or pending
                if expired or not unsettled_interruption(result, latest) or not (pending or timeout_receipt_occupied(directory)):
                    break
        except BlockingIOError:
            if expired:
                latest = read(directory)
                if any(latest.get(key) != saved.get(key) for key in cursor):
                    return superseded_wait_result(result['request_id'], latest), latest
                outcome = newer_wait_outcome(result, latest)
                if outcome is not None:
                    return outcome, latest
                # Leave timeout attribution to a later locked read.
                return {**result, 'timeout_attribution_unresolved': True}, saved
    if any(latest.get(key) != saved.get(key) for key in cursor):
        return superseded_wait_result(result['request_id'], latest), latest
    result = newer_receipt_grace_result(result, latest) or result
    if unsettled_interruption(result, latest) and (
            not saw_pending or has_pending_timeout_receipt(latest) or timeout_receipt_occupied(directory)):
        result = {**result, 'timeout_attribution_unresolved': True}
    return result, latest


def retained_activity_supersedes_interruption(retained, observed, meta):
    # The return path must respect the same activity ordering as remember,
    # even with no timeout receipt or claim. Busy terminal failures remain
    # subject to the separate, bounded receipt-grace policy.
    return (not meta.get('pending_dispatch') and retained.get('status') in {'running', 'needs_input'}
            and timeout_active_conflicts_with_interruption(retained, observed, meta))


def newer_wait_outcome(result, meta):
    retained = meta.get('current_result') or {}
    session = meta.get('session_id')
    question = retained.get('status') == 'needs_input' and retained.get('questions')
    completion = (retained.get('status') == 'complete' and retained.get('native_status') == 'idle'
                  and settled_deadline_result(retained))
    if (not meta.get('pending_dispatch') and session
            and retained.get('session_id') == result.get('session_id') == session
            and (question or completion)
            and newer_retained_observation(retained, result, meta)):
        return retained


def newer_receipt_grace_result(result, meta):
    retained = meta.get('current_result') or {}
    # Newer exact running evidence keeps the waiter observing. A pending
    # question instead returns control to the caller, even during receipt grace.
    pending_question = retained.get('status') == 'needs_input' and retained.get('questions')
    if (retained_activity_supersedes_interruption(retained, result, meta)
            or ((settled_deadline_result(retained) or retained.get('status') in {'running', 'interrupted'}
                 or pending_question) and newer_retained_observation(retained, result, meta))):
        return retained


def wait(directory, request_id=None):
    # A newer retained observation can invalidate a provisional terminal result.
    # Keep the original cursor while observing again rather than returning running.
    if request_id is None:
        with locked(directory / 'control.lock'):
            request_id = read(directory).get('current_request_id')
    while True:
        result = wait_once(directory, request_id)
        if result['status'] in TERMINAL or result['status'] in {'needs_input', 'superseded'}:
            return result


def wait_once(directory, request_id=None):
    with locked(directory / 'control.lock'):
        meta = read(directory)
    if request_id is not None and meta.get('current_request_id') != request_id:
        return wait_result(directory, {}, request_id)
    current = status(directory)
    if current['status'] in TERMINAL or current['status'] == 'needs_input':
        return wait_result(directory, current, meta.get('current_request_id'))
    def observer(event):
        if read(directory).get('current_request_id') != meta['current_request_id']:
            raise RequestAdvanced()
        observe(directory, event)
    receipt_deadline = None
    try:
        result = client(directory).wait(
            meta['session_id'], meta['current_request_id'], observer=observer, timeout=5)
        if result.get('wait_timed_out'):
            result = status(directory)  # Recheck retained state between bounded observations.
        else:
            if result.get('status') == 'interrupted':
                receipt_deadline = time.monotonic() + WAIT_TIMEOUT_RECEIPT_SECONDS
            remember(directory, result)
    except RequestAdvanced:
        result = {'status': 'superseded', 'request_id': meta['current_request_id']}
    except OSError:
        result = status(directory)  # Terminal receipt survives idle server reaping.
    return wait_result(directory, result, meta.get('current_request_id'), receipt_deadline=receipt_deadline)


def start(args):
    batch.credential_check(batch.KEY)
    task = Path(args.task_file).read_text()
    if not task.strip():
        raise ValueError('Task file is empty')
    if args.timeout is not None and args.timeout < 0:
        raise ValueError('Timeout must be positive or 0 for unlimited')
    model = args.model if args.model.startswith('openai/') else 'openai/' + args.model
    if not re.fullmatch(r'openai/[A-Za-z0-9][A-Za-z0-9._-]*', model):
        raise ValueError('Expected an explicit direct OpenAI model ID')
    limits = batch.model_limits(model, args)
    budget = batch.output_budget(args, {}, limits)
    steps = batch.step_limit(args, {})
    worktree = str(batch.validate_worktree(args.worktree))
    spec = hashlib.sha256(json.dumps({'task': task, 'worktree': worktree, 'model': model, 'reasoning': args.reasoning,
        'write': args.allow_write, 'commands': args.allow_commands, 'long_context': args.long_context,
        'steps': steps, 'output': budget, 'limits': limits, 'timeout': args.timeout}, sort_keys=True).encode()).hexdigest()
    directory = batch.STATE / (args.worker_id or spec[:32])
    metadata = directory / 'metadata.json'
    if metadata.exists() or metadata.is_symlink():
        previous = read(directory)
        if previous.get('backend') != 'native-server' or previous.get('start_spec_sha256') != spec:
            raise ValueError('Worker ID already exists with a different initial assignment; nothing was replayed')
        initial_id = previous.get('initial_submission_id')
        if not initial_id:
            raise ValueError('Initial submission identity is unavailable; inspect retained receipts. Nothing was replayed.')
        if args.submission_id is not None and args.submission_id != initial_id:
            raise ValueError('Submission ID differs from the initial assignment; nothing was replayed')
        require_known_dispatch(directory)
        return send(directory, task, initial_id)
    with batch.credit_lock():
        batch.credit_preflight()
    batch.private_dir(directory)
    # Older wait commands could leave a control lock before initialization.
    for entry in directory.iterdir():
        initialization_file = entry.name in ('settings.json', 'server-auth', 'control.lock') or entry.name.startswith('.receipt-')
        if not initialization_file or entry.is_symlink() or not entry.is_file():
            raise ValueError('Worker has retained state without metadata. Inspect it before starting work.')
    settings = batch.config(model, args.reasoning, args.allow_write, steps, key=batch.KEY, worktree=worktree, limits=limits)
    settings = live_settings(settings, allow_commands=args.allow_commands, long_context=args.long_context,
                             shell_plugin=SHELL_PLUGIN.as_uri())
    settings['agent']['worker']['prompt'] = ('Follow the explicit delegated task, applicable AGENTS.md and its closed command/validation allowlist. '
        'Read applicable nested instructions before edits. No review, CI, PR, controller, commit, push or publication authority is implied. '
        'Use questions for required clarification. Report partial effects and proof limits honestly. Tool permissions are not an OS sandbox.')
    command_env = {}
    if args.allow_commands:
        command_env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin')}
        for name in ('JAVA_HOME', 'GRADLE_USER_HOME', 'GOCACHE', 'GOMODCACHE', 'DOCKER_HOST', 'DOCKER_CONTEXT'):
            if os.environ.get(name):
                command_env[name] = os.environ[name]
        # Build caches are shared with the user: a per-run HOME would otherwise give
        # every run its own Go build and module cache that nothing ever removes.
        command_env.setdefault('GRADLE_USER_HOME', str(Path.home() / '.gradle'))
        command_env.setdefault('GOCACHE', str(Path.home() / '.cache/go-build'))
        command_env.setdefault('GOMODCACHE', str(Path.home() / 'go/pkg/mod'))
    atomic(directory / 'settings.json', settings)
    with (directory / 'server-auth').open('w') as password_file:
        os.fchmod(password_file.fileno(), 0o600)
        password_file.write(secrets.token_urlsafe(32))
        password_file.flush()
        os.fsync(password_file.fileno())
    initial_id = args.submission_id or hashlib.sha256(task.encode()).hexdigest()
    atomic(directory / 'metadata.json', {'backend': 'native-server', 'initial_submission_id': initial_id, 'start_spec_sha256': spec, 'settings_sha256': settings_digest(settings), 'status': 'starting', 'run_id': directory.name, 'worktree': worktree,
        'model': model, 'reasoning': args.reasoning, 'model_limits': limits, 'model_limits_explicit': bool(args.context_window or args.model_output_limit),
        'allow_write': args.allow_write, 'allow_commands': args.allow_commands, 'long_context': args.long_context,
        'steps': steps, 'steps_explicit': steps is not None, 'output_override': budget, 'output_limit_explicit': budget is not None,
        'max_output_tokens': budget or min(32000, limits['output']), 'timeout_seconds': args.timeout or None,
        'command_environment': command_env, 'idle_reap_seconds': 30, 'server_lifecycle': 'new'})
    return send(directory, task, initial_id)




def reply(directory, question_id, answers):
    require_known_dispatch(directory)
    if not isinstance(answers, list) or any(not isinstance(answer, list) or any(not isinstance(label, str) for label in answer) for answer in answers):
        raise ValueError('Answers must be an array of arrays of strings')
    with batch.credit_lock():
        batch.credit_preflight()
        meta = read(directory)
        return client(directory).reply(meta['session_id'], question_id, answers)


def require_control_result(directory, saved, *, observed=None):
    # Caller holds metadata.lock through the control effect this check authorizes.
    latest = read(directory)
    request = latest.get('current_request_id')
    pending_timeout = latest.get('pending_timeout_cancellation') or {}
    if request and pending_timeout.get('request_id') == request:
        if latest.get('manual_abort_uncertain') == request:
            raise ValueError('Prior request has unresolved timeout attribution; controls were not changed. '
                             'Confirm backend shutdown or wait for idle reaping, then run cancel on the stopped '
                             'worker before retrying. A live cancel does not clear competing abort evidence.')
        raise ValueError('Prior request has unresolved timeout attribution; controls were not changed. '
                         'Wait for a definitive result or explicitly cancel, then retry.')
    retained = latest.get('current_result') or {}
    cancellation = latest.get('request_cancellation') or {}
    settled_timeout = cancellation.get('timeout_seconds') and cancellation.get('request_id') == request
    if request and (observed is not None or definitive_result(retained) or provisional_partial_result(retained)
                    or settled_timeout):
        repair_terminal_projection(directory, saved, required=True, observed=observed if observed is not None else retained,
                                   for_controls=True, metadata_locked=True)
    return latest


def configure_idle(directory, args):
    if not any(getattr(args, field, None) is not None for field in CONTROL_OVERRIDE_FIELDS):
        return
    with locked(directory / 'control.lock'), locked(directory / 'launch.lock'):
        require_timeout_receipt_settled(directory)
        meta = read(directory)
        if meta.get('pending_submission') or meta.get('pending_dispatch'):
            raise ValueError('Pending native submission is uncertain; inspect retained state before changing controls')
        if meta.get('server_lifecycle') == 'starting':
            raise ValueError('Native backend is starting; retry controls after it is running or stopped')
        limits = batch.model_limits(meta['model'], args, meta)
        budget = batch.output_budget(args, meta, limits)
        steps = batch.step_limit(args, meta)
        timeout = getattr(args, 'timeout', None)
        if timeout is not None and timeout < 0:
            raise ValueError('Timeout must be positive or 0 for unlimited')
        running = meta.get('server_lifecycle') == 'running'
        if running:
            api = client(directory)
            if meta.get('current_request_id'):
                state = api.snapshot(meta['session_id'], meta['current_request_id'])
            else:
                state = {'native_status': api.request('GET', '/session/status').get(meta['session_id'], {'type': 'idle'})['type'],
                         'questions': api.questions(meta['session_id'])}
            if (state['native_status'] != 'idle' or state['questions']
                    or (meta.get('current_request_id') and (state.get('status') not in TERMINAL
                        or state.get('request_id') != meta['current_request_id']
                        or state.get('session_id', meta['session_id']) != meta['session_id']))):
                raise ValueError('Control overrides require an idle worker; send without overrides to follow up live')
            if meta.get('current_request_id'):
                if active_result_blocks_idle(meta.get('current_result') or {}, state, meta):
                    raise ValueError('Native activity was retained; controls were not changed. '
                                     'A fresh, provably later idle observation is required.')
                remember(directory, state, control_final=True)
            with locked(directory / 'metadata.lock'):
                latest = read(directory)
                identity = ('session_id', 'current_request_id', 'latest_turn', 'server_lifecycle',
                            'owner_pid', 'owner_start_ticks', 'owner_pgid',
                            'native_server_pid', 'native_server_start_ticks', 'native_server_pgid')
                if (any(latest.get(key) != meta.get(key) for key in identity)
                        or latest.get('pending_dispatch') or latest.get('pending_submission')):
                    raise ValueError('Native backend or request changed; controls were not changed')
                require_control_result(directory, meta, observed=state)
                # Stop only this idle managed backend; the native DB/session remains.
                if not signal_owned(meta, 'owner', signal.SIGTERM):
                    raise ValueError('Idle backend signal not confirmed; controls were not changed')
            deadline = time.monotonic() + 10
            while read(directory).get('server_lifecycle') != 'stopped' and time.monotonic() < deadline:
                time.sleep(0.05)
            if read(directory).get('server_lifecycle') != 'stopped':
                raise ValueError('Idle backend shutdown not confirmed; controls were not changed')
        with locked(directory / 'metadata.lock'):
            latest = require_control_result(directory, meta)
            long_context = meta.get('long_context', False) if args.long_context is None else args.long_context
            settings = batch.config(meta['model'], meta['reasoning'], meta['allow_write'], steps,
                key=batch.KEY, worktree=meta['worktree'], limits=limits, long_context=long_context)
            settings = live_settings(settings, allow_commands=meta.get('allow_commands', False), long_context=long_context,
                shell_plugin=SHELL_PLUGIN.as_uri())
            settings['agent']['worker']['prompt'] = json.loads((directory / 'settings.json').read_text())['agent']['worker']['prompt']
            # Mark the transaction first: failure at either following write must block launch.
            latest['controls_pending'] = True
            atomic(directory / 'metadata.json', latest)
            atomic(directory / 'settings.json', settings)
            latest.update(controls_pending=False, settings_sha256=settings_digest(settings),
                steps=steps, steps_explicit=steps is not None, output_override=budget,
                output_limit_explicit=budget is not None, max_output_tokens=budget or min(32000, limits['output']),
                model_limits=limits, model_limits_explicit=bool(meta.get('model_limits_explicit') or args.context_window or args.model_output_limit),
                long_context=long_context, timeout_seconds=meta.get('timeout_seconds') if timeout is None else timeout or None)
            atomic(directory / 'metadata.json', latest)


def recorded_process_exited(meta, kind):
    pid, ticks = meta.get(f'{kind}_pid'), meta.get(f'{kind}_start_ticks')
    if not pid or not ticks:
        return False
    observed = process_stat(pid)
    if observed is not None:
        observed_ticks, state = observed
        return observed_ticks != ticks or state in {'Z', 'X', 'x'}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return False


def native_process_exited(meta):
    return recorded_process_exited(meta, 'native_server')


def settle_shutdown(directory, saved):
    exited = native_process_exited(saved)
    with locked(directory / 'metadata.lock'):
        latest = read(directory)
        stopped = latest.get('server_lifecycle') == 'stopped'
        if not stopped and latest.get('server_lifecycle') != saved.get('server_lifecycle'):
            raise ValueError('Native backend changed during shutdown; shutdown not confirmed')
        for kind in ('owner', 'native_server'):
            for field in ('pid', 'start_ticks', 'pgid'):
                key = f'{kind}_{field}'
                if field == 'pid' and stopped and latest.get(key) is None:
                    continue
                if latest.get(key) != saved.get(key):
                    raise ValueError('Native backend changed during shutdown; shutdown not confirmed')
        if stopped:
            return True
        if exited:
            latest.update(server_lifecycle='stopped', owner_pid=None, native_server_pid=None)
            atomic(directory / 'metadata.json', latest)
        return exited


def shutdown_work_active(result):
    return (result.get('status') in {'running', 'needs_input'}
            or result.get('native_status') in {'busy', 'retry'} or result.get('questions'))


def wait_for_shutdown(directory, meta, signalled, deadline):
    while not settle_shutdown(directory, meta):
        if not signalled:
            raise ValueError('Native cleanup confirmed, but a verified owned backend could not be signaled; shutdown not confirmed')
        if time.monotonic() >= deadline:
            raise ValueError('Backend shutdown not confirmed; inspect private lifecycle state')
        time.sleep(0.05)


def cancel_stopped_request(directory, saved):
    # The caller holds control.lock. Do not clear a receipt after a launch has begun.
    with locked(directory / 'launch.lock'), locked(directory / 'metadata.lock'):
        latest = read(directory)
        cursor = ('session_id', 'current_request_id', 'latest_turn', 'owner_start_ticks', 'native_server_start_ticks')
        if (latest.get('server_lifecycle') != 'stopped' or any(
                latest.get(key) != saved.get(key) for key in cursor)):
            raise ValueError('Native backend changed before stopped cancellation; inspect status and retry')
        pending = latest.get('pending_timeout_cancellation') or {}
        if pending.get('request_id') and pending['request_id'] == latest.get('current_request_id'):
            retained = latest.get('current_result') or {}
            try:
                recover_manual_dispatch(directory, latest, retained)
            except (OSError, ValueError) as error:
                raise ValueError(f'Could not durably confirm the stopped request; '
                                 f'pending timeout was retained. Retry cancel: {error}') from error
            if latest.get('manual_abort_uncertain') == pending['request_id']:
                # Explicit reset on the stopped worker clears competing evidence without assigning a cause.
                latest['pending_timeout_cancellation'] = None
                latest['manual_abort_uncertain'] = None
            commit_retained_timeout(directory, latest, discard_pending=True, report_projection_failure=True)
        else:
            batch.sync_directory(directory)


def shutdown_orphan(directory):
    # Caller holds control.lock. Exclude owner launch for the whole observation and signal.
    with locked(directory / 'launch.lock'), locked(directory / 'server.lock', blocking=False):
        meta = read(directory)
        if meta.get('server_lifecycle') != 'running' or not recorded_process_exited(meta, 'owner'):
            raise ValueError('Orphan shutdown requires a recorded running backend and proof that its owner exited')
        session, request = meta.get('session_id'), meta.get('current_request_id')
        if not session or not request or meta.get('pending_dispatch'):
            raise ValueError('Orphan shutdown requires an exact, confirmed native request')
        observed = client(directory).cancellation_snapshot(session, request)
        if (observed.get('request_id') != request or observed.get('session_id', session) != session
                or observed.get('native_status') != 'idle'
                or shutdown_work_active(observed)):
            raise ValueError('Orphan shutdown requires a fresh exact idle observation without active work')
        if not provisional_idle_result(observed):
            raise ValueError('Orphan shutdown requires a provisional idle result; use ordinary shutdown for a definitive result')
        try:
            with locked(directory / 'metadata.lock'):
                latest = read(directory)
                identity = ('session_id', 'current_request_id', 'latest_turn', 'server_lifecycle',
                            'owner_pid', 'owner_start_ticks', 'owner_pgid',
                            'native_server_pid', 'native_server_start_ticks', 'native_server_pgid')
                if (any(latest.get(key) != meta.get(key) for key in identity) or latest.get('pending_dispatch')
                        or not recorded_process_exited(latest, 'owner')):
                    raise ValueError('Exact orphan backend or its confirmed request changed')
                retain_orphan_result(directory, latest, observed)
                signalled = signal_owned(latest, 'native_server', signal.SIGTERM)
        except (OSError, ValueError) as error:
            raise ValueError(f'Could not durably retain the orphan result; backend retained for inspection. '
                             f'Retry shutdown: {error}') from error
        wait_for_shutdown(directory, meta, signalled, time.monotonic() + 10)


def retain_orphan_result(directory, latest, observed):
    # The caller holds metadata.lock from identity verification through the signal.
    retained = latest.get('current_result') or {}
    exact = (retained.get('request_id') == latest['current_request_id']
             and retained.get('session_id', latest['session_id']) == latest['session_id'])
    if exact and shutdown_work_active(retained) and (
            older_observation(retained, observed) or overlapping_observations(retained, observed)):
        raise ValueError('Native activity was retained during or after the idle observation')
    if exact and (definitive_result(retained) or (provisional_idle_result(retained)
            and (not observed.get('text') or observed['text'] == retained.get('text')
                 or older_observation(retained, observed)))):
        batch.sync_directory(directory)
        return
    if exact and retained.get('text') and not observed.get('text'):
        observed = {**observed, 'text': retained['text']}
    persist_result(directory, latest, observed, report_projection_failure=True)


def shutdown_receipt_error(status, error):
    label = 'interruption' if status == 'interrupted' else 'terminal result'
    return ValueError(f'Could not durably retain the final {label}; '
                      f'backend retained for inspection. Retry shutdown: {error}')


def signal_after_shutdown_result(directory, saved, observed):
    try:
        with locked(directory / 'metadata.lock'):
            latest = read(directory)
            retained = latest.get('current_result') or {}
            cursor = ('session_id', 'current_request_id', 'latest_turn', 'server_lifecycle',
                      'owner_pid', 'owner_start_ticks', 'owner_pgid',
                      'native_server_pid', 'native_server_start_ticks', 'native_server_pgid')
            if (any(latest.get(key) != saved.get(key) for key in cursor) or latest.get('pending_dispatch')
                    or retained.get('request_id') != saved.get('current_request_id')
                    or retained.get('session_id', saved['session_id']) != saved['session_id']
                    or not definitive_result(retained) or shutdown_work_active(retained)):
                raise ValueError('Exact terminal result is absent from the current receipt')
            expected = with_timeout_diagnostic(observed, latest)
            if result_outcome(retained) != result_outcome(expected):
                raise ValueError('The retained terminal result conflicts with the final native observation')
            batch.sync_directory(directory)
            return signal_owned(saved, 'owner', signal.SIGTERM) or signal_owned(saved, 'native_server', signal.SIGTERM)
    except (OSError, ValueError) as error:
        raise shutdown_receipt_error(observed['status'], error) from error


def observe_shutdown_idle(api, session, deadline, *, recheck=False):
    while time.monotonic() < deadline:
        try:
            if recheck:
                idle = api.cancellation_shutdown_idle(session, deadline=deadline) is True
            else:
                idle = api.cancellation_status(session, deadline=deadline) == 'idle'
        except TimeoutError:
            pass
        else:
            if idle or recheck:
                return idle
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(0.05, remaining))
    raise TimeoutError('Native shutdown idle wait expired')


def finish_unsent_dispatch_shutdown(directory, saved):
    # Caller holds control.lock. Keep another launch out until this backend has stopped.
    with locked(directory / 'launch.lock'):
        session, request = saved['session_id'], saved['current_request_id']
        receipt = read_unsent_dispatch_receipt(directory, saved)
        if not receipt:
            raise ValueError('Unsent dispatch shutdown requires proof for the exact retained request')
        local = receipt.get('dispatch_prepared_locally') is True
        api = client(directory, manual_abort=True)
        observed = (api.cancellation_unsent_snapshot(session, request) if local
                    else api.cancellation_snapshot(session, request))
        expect_message_present = not local
        if (observed.get('request_id') != request or observed.get('session_id') != session
                or observed.get('current_user_request_observed') is not expect_message_present
                or observed.get('native_status') != 'idle'
                or observed.get('status') != 'queued' or observed.get('execution_observed') is not False
                or observed.get('questions') != []):
            raise ValueError('Unsent dispatch shutdown requires a fresh exact idle request without execution or questions')
        with locked(directory / 'metadata.lock'):
            latest = read(directory)
            guards = ('session_id', 'current_request_id', 'latest_turn', 'pending_dispatch', 'server_lifecycle',
                      'dispatch_not_attempted', 'owner_pid', 'owner_start_ticks', 'owner_pgid',
                      'native_server_pid', 'native_server_start_ticks', 'native_server_pgid')
            retained = latest.get('current_result') or {}
            conflicting = (retained.get('request_id') == request and retained.get('session_id', session) == session and (
                retained.get('execution_observed') or definitive_result(retained)
                or (shutdown_work_active(retained) and (
                    older_observation(retained, observed) or overlapping_observations(retained, observed)))))
            if (any(latest.get(key) != saved.get(key) for key in guards) or conflicting
                    or read_unsent_dispatch_receipt(directory, latest) != receipt):
                raise ValueError('Unsent dispatch shutdown proof changed; backend retained for inspection')
            batch.sync_directory(directory / latest['pending_dispatch'])
            latest['stop_requested'] = True
            atomic(directory / 'metadata.json', latest)
            signalled = signal_owned(saved, 'owner', signal.SIGTERM) or signal_owned(saved, 'native_server', signal.SIGTERM)
        wait_for_shutdown(directory, saved, signalled, time.monotonic() + SHUTDOWN_IDLE_SECONDS)


def finish_shutdown(directory, api, meta):
    session = meta['session_id']
    deadline = time.monotonic() + SHUTDOWN_IDLE_SECONDS
    try:
        observe_shutdown_idle(api, session, deadline)
    except (OSError, ValueError) as error:
        raise ValueError(f'Native cancellation cleanup not confirmed; backend retained for inspection: {error}') from error
    # Capture the result before signaling, while native cleanup is known to be complete.
    request_id = meta.get('current_request_id')
    if request_id:
        try:
            observed = api.cancellation_snapshot(session, request_id)
        except (OSError, ValueError) as error:
            report_stop_receipt_failure('observe the terminal result after the first native idle check', error)
            # The first idle check no longer establishes cleanup after a missed observation.
            try:
                idle = observe_shutdown_idle(api, session, deadline, recheck=True)
            except (OSError, ValueError) as check_error:
                raise ValueError('Native cancellation cleanup not confirmed on recheck; backend retained for inspection') from check_error
            latest = read(directory)
            retained = latest.get('current_result') or {}
            if (not idle or latest.get('session_id') != session or latest.get('current_request_id') != request_id
                    or latest.get('latest_turn') != meta.get('latest_turn') or latest.get('pending_dispatch')
                    or latest.get('pending_timeout_cancellation')
                    or retained.get('request_id') != request_id or not definitive_result(retained)
                    or shutdown_work_active(retained)):
                raise ValueError('Native cancellation cleanup not confirmed after snapshot failure; '
                                 'fresh idle and exact terminal evidence are required')
            observed = retained
        else:
            if observed.get('request_id') == request_id and shutdown_work_active(observed):
                raise ValueError('Native cancellation cleanup not confirmed; active work observed, backend retained for inspection')
            if (observed.get('request_id') != request_id or observed.get('session_id', session) != session
                    or not definitive_result(observed)
                    or (not observed.get('execution_observed') and read(directory).get('pending_dispatch'))):
                raise ValueError('Native cancellation cleanup not confirmed; exact terminal evidence is required')
            try:
                if active_result_blocks_idle(meta.get('current_result') or {}, observed, meta):
                    raise ValueError('Previously retained native activity could not be ordered safely')
                remember(directory, observed, report_projection_failure=True, shutdown_final=True)
            except (OSError, ValueError) as error:
                raise shutdown_receipt_error(observed['status'], error) from error
        signalled = signal_after_shutdown_result(directory, meta, observed)
    else:
        signalled = signal_owned(meta, 'owner', signal.SIGTERM) or signal_owned(meta, 'native_server', signal.SIGTERM)
    wait_for_shutdown(directory, meta, signalled, time.monotonic() + SHUTDOWN_EXIT_SECONDS)


def main(argv=None):
    os.umask(0o077)
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == '_serve':
        run_server(Path(argv[1]))
        return 0
    parser = argparse.ArgumentParser(description='Managed native OpenCode live sessions; no model loop in this client')
    sub = parser.add_subparsers(dest='action', required=True)
    new = sub.add_parser('start')
    for flag in ('task-file', 'worktree', 'model'):
        new.add_argument('--' + flag, required=True)
    new.add_argument('--reasoning', '--variant', required=True, choices=batch.REASONING_CHOICES)
    new.add_argument('--wait', action='store_true', help='Print the start receipt, then block on native events')
    new.add_argument('--worker-id', type=batch.run_id, help='Optional stable ID: exactly 32 lowercase hexadecimal characters (for example, 0123456789abcdef0123456789abcdef); omit to generate one. The same initial assignment is not replayed')
    new.add_argument('--submission-id', help='Owner-supplied idempotency key for this task')
    for flag in ('allow-write', 'allow-commands'):
        help_text = {'allow-write': 'Enable native edit tools; does not restrict Bash filesystem writes',
            'allow-commands': 'Grant broad native Bash execution, including writes/tests; omit for read-only or Validation NONE tasks'}[flag]
        new.add_argument('--' + flag, action='store_true', help=help_text)
    new.add_argument('--long-context', action=argparse.BooleanOptionalAction, default=False,
        help='Opt in to full-window native compaction policy; --no-long-context restores early compaction')
    for flag in ('max-output-tokens', 'max-steps', 'context-window', 'model-output-limit', 'timeout'):
        new.add_argument('--' + flag, type=int, help=('Advisory native step target, not an enforced tool-call cap; 0 clears saved target' if flag == 'max-steps' else None))
    for name in ('send', 'resume', 'wait', 'status', 'result', 'cancel', 'shutdown', 'reply'):
        item = sub.add_parser(name)
        item.add_argument('run_id', type=batch.run_id)
        if name in ('send', 'resume'):
            item.add_argument('--task-file', required=True)
            item.add_argument('--submission-id', help='Same key/task returns the prior receipt without replay')
            for flag in ('max-output-tokens', 'max-steps', 'context-window', 'model-output-limit', 'timeout'):
                item.add_argument('--' + flag, type=int, help=('Advisory native step target, not an enforced tool-call cap; 0 clears saved target' if flag == 'max-steps' else None))
            item.add_argument('--long-context', action=argparse.BooleanOptionalAction, default=None)
        if name == 'shutdown':
            item.add_argument('--orphan', action='store_true', help='Stop an exact idle native backend whose recorded owner exited')
        if name == 'reply':
            item.add_argument('--question-id', required=True)
            item.add_argument('--answers-file', required=True, help='JSON file containing one array of selected answer strings per question, for example [["Proceed"]]')
    args = parser.parse_args(argv)
    if args.action == 'start':
        batch.private_dir(batch.STATE)
        with locked(batch.STATE / 'start.lock'):
            result = start(args)
    else:
        directory = batch.STATE / args.run_id
        if not (directory / 'metadata.json').is_file():
            raise ValueError(f'Unknown worker ID: {args.run_id}')
        batch.private_dir(batch.STATE)
        batch.private_dir(directory)
        if args.action in ('send', 'resume'):
            result = send(directory, Path(args.task_file).read_text(), args.submission_id, controls=args)
        elif args.action == 'wait':
            result = wait(directory)
        elif args.action in ('status', 'result'):
            result = status(directory)
            if args.action == 'result':
                print(result.get('text', ''))
                return 0
        elif args.action == 'reply':
            meta = read(directory)
            reply(directory, args.question_id, json.loads(Path(args.answers_file).read_text()))
            result = {'run_id': directory.name, 'status': 'answer_submitted'}
        else:
            # Serialize cancellation and shutdown, including native cleanup, against send.
            with locked(directory / 'control.lock'):
                meta = read(directory)
                if meta.get('server_lifecycle') == 'starting':
                    raise ValueError(f'Backend is starting; retry {args.action} after it reports running or stopped')
                require_timeout_receipt_settled(directory, shutdown_meta=meta if args.action == 'shutdown' else None)
                if getattr(args, 'orphan', False):
                    shutdown_orphan(directory)
                elif (args.action == 'shutdown' and meta.get('server_lifecycle') == 'running'
                      and dispatch_proved_unsent(directory, meta)):
                    finish_unsent_dispatch_shutdown(directory, meta)
                else:
                    if args.action == 'shutdown':
                        update(directory, stop_requested=True)
                    if meta.get('server_lifecycle') == 'running':
                        api = client(directory, manual_abort=True)
                        cancel_request(directory, api, meta['session_id'], meta)
                        if args.action == 'shutdown':
                            finish_shutdown(directory, api, meta)
                    elif args.action == 'cancel' and meta.get('server_lifecycle') == 'stopped':
                        cancel_stopped_request(directory, meta)
            result = {'run_id': directory.name, 'status': 'cancel_requested' if args.action == 'cancel' else 'stopped'}
    if args.action == 'start' and args.wait:
        print(json.dumps(result), flush=True)
        result = wait(batch.STATE / result['run_id'], result.get('request_id'))
    print(json.dumps(result))
    if args.action == 'wait' or (args.action == 'start' and args.wait):
        return {'complete': 0, 'incomplete': 2, 'needs_input': 3, 'superseded': 4, 'interrupted': 124}.get(result['status'], 1)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print('api-worker: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
