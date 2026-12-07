"""Thin authenticated loopback HTTP/SSE transport; OpenCode owns all agent execution."""
import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DISPATCH_GRACE_SECONDS = 10
CANCELLATION_SNAPSHOT_SECONDS = 1
REQUEST_MARKER = 'opencode_worker_request_id'
ID_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
# A fallback witness is valid only in the live process that minted it.
# A fork inherits this value but is not entitled to use it.
_OBSERVER_PID = os.getpid()
_OBSERVER_ID = secrets.token_hex(16)


def boot_id():
    """Identify the monotonic clock epoch; unavailable identity must never imply comparability."""
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() or None
    except (OSError, UnicodeError):
        return None


def local_observer_id():
    return _OBSERVER_ID if os.getpid() == _OBSERVER_PID else None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, url):
        return None


def snapshot_due(event, last_snapshot):
    """Reconcile lifecycle and question changes immediately; throttle other events to once a second."""
    kind = event.get('type', '')
    return (kind in {'server.connected', 'session.status', 'session.idle', 'session.error', 'message.updated'}
            or kind.startswith('question.') or time.monotonic() - last_snapshot >= 1)


def native_id(prefix):
    # OpenCode 1.19.5 encodes milliseconds and an in-process counter in six
    # bytes. Use the millisecond prefix and an independent random suffix.
    timestamp = (time.time_ns() // 1_000_000 * 0x1000) & 0xffffffffffff
    suffix = ''.join(secrets.choice(ID_ALPHABET) for _ in range(14))
    return f'{prefix}_{timestamp:012x}{suffix}'


def ordered_messages(messages):
    # A locally reserved ID can predate the native insertion of its message.
    # OpenCode compares creation times first and uses IDs for ties.
    if all(isinstance((message['info'].get('time') or {}).get('created'), (int, float)) for message in messages):
        return sorted(messages, key=lambda message: (message['info']['time']['created'], message['info']['id']))
    return sorted(messages, key=lambda message: message['info']['id'])


def request_history(messages, message_id):
    """Follow only pinned native auto-compaction markers until the next explicit turn."""
    return _request_history(ordered_messages(list(messages)), message_id)


def _request_history(ordered, message_id):
    start = next((index for index, message in enumerate(ordered) if message['info']['id'] == message_id), None)
    if start is None:
        return [], None  # No ancestry proof: never borrow an arbitrary later assistant answer.
    parents, compactions, completed_compactions = {message_id}, set(), set()
    overflow_compactions = set()
    last_user = message_id
    candidates = []
    for message in ordered[start + 1:]:
        info, parts = message['info'], message['parts']
        if info.get('role') == 'user':
            automatic = any(part.get('type') == 'compaction' and part.get('auto') is True for part in parts)
            continuation = any(part.get('type') == 'text' and part.get('synthetic') is True
                and (part.get('metadata') or {}).get('compaction_continue') is True for part in parts)
            if automatic and last_user in parents | compactions:
                compactions.add(info['id'])
                if any(part.get('type') == 'compaction' and part.get('auto') is True
                       and part.get('overflow') is True for part in parts):
                    overflow_compactions.add(info['id'])
            elif continuation and last_user in completed_compactions:
                parents.add(info['id'])
            elif (last_user in completed_compactions & overflow_compactions
                  and any(part.get('type') == 'text'
                          and (part.get('metadata') or {}).get(REQUEST_MARKER) == message_id for part in parts)):
                # Pinned native overflow replay copies original part metadata, not IDs.
                parents.add(info['id'])
            else:
                break  # A manual follow-up is a distinct request, even if its text is identical.
            last_user = info['id']
        elif info.get('role') == 'assistant':
            if info.get('summary'):
                if info.get('parentID') in compactions:
                    if info.get('error'):
                        candidates.append(message)  # Owned compaction failure, never a final answer.
                    elif info.get('finish') in {'stop', 'length'} and info.get('time', {}).get('completed'):
                        completed_compactions.add(info['parentID'])
                continue  # A compaction summary is not the delegated task's final answer.
            if info.get('parentID') in parents:
                candidates.append(message)
    return candidates, last_user


def request_assistants(messages, message_id):
    return request_history(messages, message_id)[0]


class NativeClient:
    def __init__(self, url, password, directory):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or not parsed.port or parsed.username or parsed.path:
            raise ValueError('Native endpoint must be an authenticated HTTP loopback origin')
        self.url = url
        self.directory = str(directory)
        self.authorization = 'Basic ' + base64.b64encode(('opencode:' + password).encode()).decode()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.dispatch_context = {}
        self.deadline = None
        self.idle_unfinished = {}
        self.restored_idle_requests = set()
        self.idle_evidence_invalidated_at = {}

    def restore_idle_evidence(self, session_id, message_id, result):
        """Reuse request-specific stability only within the same boot clock epoch."""
        key = (session_id, message_id)
        if key in self.restored_idle_requests or key in self.idle_unfinished:
            return
        self.restored_idle_requests.add(key)
        evidence = result.get('idle_unfinished_evidence') or {}
        epoch = boot_id()
        if (result.get('session_id') == session_id and result.get('request_id') == message_id
                and result.get('native_status') == 'idle' and epoch
                and evidence.get('boot_id') == epoch
                and isinstance(evidence.get('signature'), str)
                and isinstance(evidence.get('since'), (int, float))
                and 0 <= evidence['since'] <= time.monotonic()
                and evidence['since'] > self.idle_evidence_invalidated_at.get(session_id, -1)):
            self.idle_unfinished[(session_id, message_id)] = (evidence['signature'], evidence['since'])

    def note_dispatch(self, session_id, message_id, acknowledged_at, error=None):
        """Attach an acknowledgement and any observed session error to this exact request."""
        context = self.dispatch_context.setdefault((session_id, message_id), {})
        context['acknowledged_at'] = acknowledged_at
        if error is not None:
            context['error'] = error

    def observe_dispatch(self, session_id, message_id, event):
        """Retain matching session errors without treating an event as dispatch acknowledgement."""
        props = event.get('properties', {})
        context = self.dispatch_context.get((session_id, message_id))
        if (context is not None and event.get('type') == 'session.error'
                and props.get('sessionID') == session_id
                and props.get('messageID') == message_id and props.get('error')):
            context['error'] = props['error']

    def open(self, method, path, body=None, timeout=15):
        query = urllib.parse.urlencode({'directory': self.directory})
        url = self.url + path + ('&' if '?' in path else '?') + query
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method, headers={
            'Authorization': self.authorization, 'Content-Type': 'application/json'})
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Native observation deadline expired')
            timeout = min(timeout, remaining)
        return self.opener.open(request, timeout=timeout)

    def request(self, method, path, body=None):
        try:
            with self.open(method, path, body) as response:
                data = response.read()
                return json.loads(data) if data else None
        except (http.client.HTTPException, UnicodeError, json.JSONDecodeError) as error:
            raise ConnectionError('Native JSON response was incomplete or invalid') from error

    def create_session(self, title='Delegated worker'):
        return self.request('POST', '/session', {'title': title})['id']

    def stage(self, session_id, task, model, reasoning):
        """Reserve prompt IDs locally before the task enters native history."""
        provider, model_id = model.split('/', 1)
        message_id = native_id('msg')
        payload = {'agent': 'worker', 'model': {'providerID': provider, 'modelID': model_id},
                   'variant': reasoning, 'parts': [{'id': native_id('prt'), 'type': 'text', 'text': task,
                                                    'metadata': {REQUEST_MARKER: message_id}}]}
        return message_id, payload

    def dispatch(self, session_id, message_id, payload):
        result = self.request('POST', f'/session/{session_id}/prompt_async', {**payload, 'messageID': message_id})
        self.note_dispatch(session_id, message_id, time.time())
        return result

    def questions(self, session_id):
        questions = self.request('GET', '/question')
        if (not isinstance(questions, list)
                or any(not isinstance(q, dict) or not isinstance(q.get('sessionID'), str)
                       or not q['sessionID'] or not isinstance(q.get('id'), str) or not q['id'] for q in questions)):
            raise ConnectionError('Malformed native question observation')
        return [q for q in questions if q['sessionID'] == session_id]

    def reply(self, session_id, question_id, answers):
        if question_id not in {q['id'] for q in self.questions(session_id)}:
            raise ValueError('Question is not pending for this worker session')
        return self.request('POST', f'/question/{question_id}/reply', {'answers': answers})

    def abort(self, session_id):
        return self.request('POST', f'/session/{session_id}/abort', {})

    def cancellation_snapshot(self, session_id, message_id):
        key = (session_id, message_id)
        started_at_ns = time.monotonic_ns()
        try:
            response = self._cancellation_observation('snapshot', session_id,
                message_id=message_id, dispatch=self.dispatch_context.get(key), idle=self.idle_unfinished.get(key))
        except (OSError, ValueError):
            self._invalidate_request_idle_evidence(key)
            raise
        result = response['result']
        # Never trust the subprocess's fallback witness. The caller brackets
        # a fresh exact observation using its own, conservatively wider interval.
        result.pop('observed_local_issuer', None)
        if (result.get('session_id') == session_id and result.get('request_id') == message_id
                and not result.get('observed_boot_id')
                and (issuer := local_observer_id())):
            result.update(observed_local_issuer=issuer, observation_started_at_ns=started_at_ns,
                          observed_at_ns=time.monotonic_ns())
        if result['native_status'] != 'idle' or result['questions']:
            self._invalidate_request_idle_evidence(key)
        else:
            if response.get('idle_invalidated'):
                self._invalidate_request_idle_evidence(key)
            if response['idle'] is None:
                self.idle_unfinished.pop(key, None)
            else:
                self.idle_unfinished[key] = tuple(response['idle'])
        return result

    def cancellation_unsent_snapshot(self, session_id, message_id):
        """Observe a locally reserved, proven-unsent request without walking history."""
        return self._cancellation_observation('unsent_snapshot', session_id, message_id=message_id)['result']

    def _cancellation_unsent_snapshot(self, session_id, message_id):
        started_at_ns = time.monotonic_ns()
        # Recheck exact absence behind the first idle sample, like the legacy
        # history-backed observation, but with a fixed number of point reads.
        for final in (False, True):
            absent = self._message_absent(session_id, message_id)
            if not final:
                questions = self.questions(session_id)
            status = self.request('GET', '/session/status').get(session_id, {'type': 'idle'})['type']
            if final:
                # The last idle sample cannot attest to outstanding questions.
                questions = self.questions(session_id)
            if not absent or questions or status != 'idle':
                break
        return {'session_id': session_id, 'request_id': message_id,
                'current_user_request_observed': not absent, 'execution_observed': None if not absent else False,
                'native_status': status, 'status': 'needs_input' if questions else
                ('queued' if status == 'idle' else 'running'), 'questions': questions,
                'observation_started_at_ns': started_at_ns, 'observed_at_ns': time.monotonic_ns(),
                'observed_boot_id': boot_id()}

    def cancellation_status(self, session_id, *, deadline):
        try:
            status = self._cancellation_observation('status', session_id, deadline=deadline)['result']
        except (OSError, ValueError):
            self._invalidate_session_idle_evidence(session_id)
            raise
        if status != 'idle':
            self._invalidate_session_idle_evidence(session_id)
        return status

    def cancellation_shutdown_idle(self, session_id, *, deadline):
        """Bounded fresh idle and no-questions evidence for shutdown recovery."""
        try:
            observation = self._cancellation_observation('shutdown_idle', session_id, deadline=deadline)
            if not isinstance(observation, dict) or not isinstance(observation.get('result'), bool):
                raise ValueError('Malformed native shutdown observation')
            idle = observation['result']
        except (OSError, ValueError):
            self._invalidate_session_idle_evidence(session_id)
            raise
        if not idle:
            self._invalidate_session_idle_evidence(session_id)
        return idle

    def _cancellation_shutdown_idle(self, session_id):
        status = self.request('GET', '/session/status').get(session_id, {'type': 'idle'})['type']
        if status != 'idle':
            return False
        if self.questions(session_id):
            return False
        # Require idle on both sides of the first question read, then check
        # again for questions that appeared during the final status read.
        status = self.request('GET', '/session/status').get(session_id, {'type': 'idle'})['type']
        return status == 'idle' and not self.questions(session_id)

    def message_absent(self, session_id, message_id):
        """Verify an exact native message is absent from an authenticated session."""
        return self._cancellation_observation('message_absent', session_id, message_id=message_id)['result']

    def _message_absent(self, session_id, message_id):
        session_path = '/session/' + urllib.parse.quote(session_id, safe='')
        try:
            self.request('GET', session_path + '/message/' + urllib.parse.quote(message_id, safe=''))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        else:
            return False
        if self.request('GET', session_path)['id'] != session_id:
            raise ValueError('Native session identity does not match the message lookup')
        return True

    def _invalidate_request_idle_evidence(self, key):
        self.idle_unfinished.pop(key, None)
        self.restored_idle_requests.add(key)

    def _invalidate_session_idle_evidence(self, session_id):
        # A status poll identifies only the session. Drop intervals that cannot
        # establish continued idleness, including evidence restored later.
        self.idle_evidence_invalidated_at[session_id] = time.monotonic()
        for key in tuple(self.idle_unfinished):
            if key[0] == session_id:
                del self.idle_unfinished[key]

    def _cancellation_observation(self, operation, session_id, *, deadline=None, **context):
        # urllib's per-I/O timeouts cannot bound a trickling HTTP response.
        # Isolate this read so cancellation can kill and reap it without touching SSE.
        now = time.monotonic()
        limit = now + CANCELLATION_SNAPSHOT_SECONDS
        deadline = limit if deadline is None else min(deadline, limit)
        if now >= deadline:
            raise TimeoutError('Native cancellation observation deadline expired')
        payload = json.dumps({
            'url': self.url, 'directory': self.directory, 'authorization': self.authorization,
            'operation': operation, 'session_id': session_id, **context,
        }).encode()
        with subprocess.Popen(
                [sys.executable, '-I', '-S', str(Path(__file__).resolve()), '--cancellation-observation'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                close_fds=True, env={}) as child:
            try:
                output, _ = child.communicate(payload, timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise TimeoutError('Native cancellation observation deadline expired') from None
            finally:
                if child.poll() is None:
                    child.kill()
        if child.returncode != 0:
            raise ConnectionError('Native cancellation observation was unavailable')
        response = json.loads(output)
        if time.monotonic() >= deadline:
            raise TimeoutError('Native cancellation observation deadline expired')
        return response

    def messages_since(self, session_id, message_id):
        path = f'/session/{session_id}/message?limit=100'
        messages, seen = {}, set()
        while True:
            try:
                with self.open('GET', path) as response:
                    page = json.load(response)
                    cursor = response.headers.get('X-Next-Cursor')
            except (http.client.HTTPException, UnicodeError, json.JSONDecodeError) as error:
                raise ConnectionError('Native message response was incomplete or invalid') from error
            messages.update((message['info']['id'], message) for message in page)
            if message_id in messages or not cursor:
                return list(messages.values())
            if cursor in seen:
                raise ValueError('Native message pagination did not advance; request ancestry is unknown')
            seen.add(cursor)
            path = f'/session/{session_id}/message?limit=100&before=' + urllib.parse.quote(cursor, safe='')

    def _snapshot_state(self, session_id, message_id, *, final_bounded=False):
        key = (session_id, message_id)

        def observe_questions():
            questions = self.questions(session_id)
            if questions:
                self._invalidate_request_idle_evidence(key)
            return questions

        try:
            if not final_bounded:
                questions = observe_questions()
            native = self.request('GET', '/session/status').get(session_id, {'type': 'idle'})['type']
            if native != 'idle':
                self._invalidate_request_idle_evidence(key)
            if final_bounded:
                # A bounded post-history idle sample is usable only with a
                # question observation taken after that sample.
                questions = observe_questions()
        except (OSError, ValueError):
            self._invalidate_request_idle_evidence(key)
            raise
        return questions, native

    def _snapshot_inputs(self, session_id, message_id, bounded_cancellation):
        if bounded_cancellation:
            # Spend the bounded budget on state checks and authoritative
            # history. A preliminary latest-page read supplies no evidence.
            _, native = self._snapshot_state(session_id, message_id)
            if native == 'idle':
                # Read the request suffix after idle and verify state and
                # questions again before using it.
                messages = self.messages_since(session_id, message_id)
                questions, native = self._snapshot_state(session_id, message_id, final_bounded=True)
                return messages, questions, native
        def post_history_state():
            if bounded_cancellation:
                return self._snapshot_state(session_id, message_id, final_bounded=True)
            return self._snapshot_state(session_id, message_id)

        messages = self.messages_since(session_id, message_id)
        questions, native = post_history_state()
        if native == 'idle':
            # Idle observed after the first read can belong to a newly finished
            # compaction/continuation. Reconcile once behind that observation.
            messages = self.messages_since(session_id, message_id)
            questions, native = post_history_state()
        return messages, questions, native

    def snapshot(self, session_id, message_id, *, bounded_cancellation=False):
        started_at_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        messages, questions, native = self._snapshot_inputs(session_id, message_id, bounded_cancellation)
        observed_at_ns = time.monotonic_ns()
        ordered = ordered_messages(messages)
        candidates, last_user = _request_history(ordered, message_id)
        result = {'session_id': session_id, 'request_id': message_id, 'status': 'running' if native != 'idle' else 'queued',
                  'native_status': native, 'text': '', 'questions': questions,
                  'observation_started_at_ns': started_at_ns, 'observed_at_ns': observed_at_ns, 'observed_boot_id': boot_id(),
                  'execution_observed': bool(candidates)}
        if not result['observed_boot_id'] and (issuer := local_observer_id()):
            result['observed_local_issuer'] = issuer
        newest_user = next((message['info']['id'] for message in reversed(ordered)
                            if message['info'].get('role') == 'user'), None)
        if newest_user is not None and newest_user == message_id:
            result['current_user_request_observed'] = True
        if questions:
            result['status'] = 'needs_input'
        if not candidates:
            context = self.dispatch_context.get((session_id, message_id))
            if not questions and native == 'idle' and context is not None:
                error = context.get('error')
                if error or time.time() - context['acknowledged_at'] >= DISPATCH_GRACE_SECONDS:
                    result.update(status='incomplete', incomplete_reason='dispatched_without_execution')
                    if error:
                        result['error'] = error
                        result['error_attribution'] = 'explicit_message_id'
            return result  # Staging/initial idle without acknowledgement is never completion.
        latest = candidates[-1]
        info, parts = latest['info'], latest['parts']
        if (info.get('parentID') != last_user and info.get('finish') == 'stop'
                and not info.get('error') and not info.get('summary')):
            result['finish_reason'] = info.get('finish')
            result['text'] = '\n\n'.join(p.get('text', '') for p in parts if p.get('type') == 'text')
            # An owned compaction/continuation supersedes an earlier stop answer.
            # Keep observing, including a bounded stable-idle failure, until the
            # newest owned user turn has its own assistant response.
            key = (session_id, message_id)
            if native == 'idle' and not questions:
                signature = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
                previous = self.idle_unfinished.get(key)
                if previous is None or previous[0] != signature:
                    self.idle_unfinished[key] = (signature, time.monotonic())
                elif time.monotonic() - previous[1] >= DISPATCH_GRACE_SECONDS:
                    result.update(status='incomplete', incomplete_reason='idle_unanswered_continuation')
                result['idle_unfinished_evidence'] = {
                    'signature': signature, 'since': self.idle_unfinished[key][1],
                    'boot_id': result['observed_boot_id']}
            elif native != 'idle':
                self.idle_unfinished.pop(key, None)
            return result
        if not info.get('summary'):
            result['text'] = '\n\n'.join(p.get('text', '') for p in parts if p.get('type') == 'text')
        if questions:
            return result
        if info.get('error'):
            error = info['error']
            result.update(status='interrupted' if error.get('name') in ('MessageAbortedError', 'AbortedError') else 'failed', error=error)
            return result
        finish = info.get('finish')
        result['finish_reason'] = finish
        key = (session_id, message_id)
        if not info.get('time', {}).get('completed'):
            if native == 'idle':
                signature = hashlib.sha256(json.dumps(latest, sort_keys=True).encode()).hexdigest()
                previous = self.idle_unfinished.get(key)
                if previous is None or previous[0] != signature:
                    self.idle_unfinished[key] = (signature, time.monotonic())
                elif time.monotonic() - previous[1] >= DISPATCH_GRACE_SECONDS:
                    result.update(status='incomplete', incomplete_reason='idle_unfinished_assistant')
                result['idle_unfinished_evidence'] = {
                    'signature': signature, 'since': self.idle_unfinished[key][1],
                    'boot_id': result['observed_boot_id']}
            else:
                self.idle_unfinished.pop(key, None)
            return result
        self.idle_unfinished.pop(key, None)
        tools = [p.get('state', {}) for p in parts if p.get('type') == 'tool']
        if finish == 'length':
            if native == 'idle':
                result.update(status='incomplete', incomplete_reason='output_limit_reached')
        elif any(s.get('status') in ('pending', 'running') for s in tools):
            if native == 'idle':
                result.update(status='incomplete', incomplete_reason='unfinished_tool_call')
        elif any(s.get('status') == 'error' and 'abort' in str(s.get('error', '')).lower() for s in tools):
            if native == 'idle':
                result.update(status='incomplete', incomplete_reason='aborted_tool_call')
        elif finish == 'stop' and not tools and result['text'].strip():
            # Native auto-compaction may continue after a completed stop message.
            # That text is provisional until the native runner is quiescent.
            if native == 'idle':
                result['status'] = 'complete'
        elif native == 'idle' and not questions:
            result.update(status='incomplete', incomplete_reason='missing_terminal_text_or_stop')
        return result

    def events(self, timeout=45):
        with self.open('GET', '/event', timeout=min(timeout, 1) if self.deadline else timeout) as response:
            data = []
            try:
                for raw in response:
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        raise TimeoutError('Native observation deadline expired')
                    line = raw.decode().rstrip('\r\n')
                    if line.startswith('data:'):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        yield json.loads('\n'.join(data))
                        data = []
            except http.client.HTTPException as error:
                raise ConnectionError(f'Native event stream ended: {error!r}') from error

    def wait(self, session_id, message_id, observer=None, timeout=None):
        old_deadline = self.deadline
        self.deadline = time.monotonic() + timeout if timeout is not None else None
        terminal = {'complete', 'incomplete', 'failed', 'interrupted', 'needs_input'}
        result = {'session_id': session_id, 'request_id': message_id, 'status': 'running'}
        try:
            while True:
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    return {**result, 'wait_timed_out': True}
                stream = None
                try:
                    stream = self.events()
                    if next(stream, None) is None:
                        raise ConnectionError('Native event stream closed before subscription')
                    result = self.snapshot(session_id, message_id)
                    if observer:
                        observer(result)
                    if result['status'] in terminal:
                        return result
                    last_snapshot = time.monotonic()
                    for event in stream:
                        if self.deadline is not None and time.monotonic() >= self.deadline:
                            return {**result, 'wait_timed_out': True}
                        self.observe_dispatch(session_id, message_id, event)
                        if observer:
                            observer(event)
                        if not snapshot_due(event, last_snapshot):
                            continue
                        result = self.snapshot(session_id, message_id)
                        last_snapshot = time.monotonic()
                        if result['status'] in terminal:
                            if observer:
                                observer(result)
                            return result
                    raise ConnectionError('Native event stream closed')
                except (ConnectionError, socket.timeout, urllib.error.URLError) as error:
                    if isinstance(error, urllib.error.HTTPError) and not (500 <= error.code < 600 or error.code in (408, 429)):
                        raise
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        return {**result, 'wait_timed_out': True}
                    try:
                        result = self.snapshot(session_id, message_id)
                    except (ConnectionError, socket.timeout, urllib.error.URLError) as error:
                        if isinstance(error, urllib.error.HTTPError) and not (500 <= error.code < 600 or error.code in (408, 429)):
                            raise
                        pass  # Preserve the last observation and retry within the deadline.
                    else:
                        if observer:
                            observer(result)
                        if result['status'] in terminal:
                            return result
                    remaining = self.deadline - time.monotonic() if self.deadline else 0.2
                    time.sleep(max(0, min(0.2, remaining)))
                finally:
                    if stream is not None:
                        stream.close()
        finally:
            self.deadline = old_deadline


def compaction_reserved(limits):
    """Keep the 250k trigger while scaling headroom for smaller model windows."""
    context = limits['context']
    # Native 1.19.5 subtracts reserved from limit.input and compares total tokens.
    # Never let fixed headroom consume a small context window.
    headroom = min(32000, limits['output'], context // 4)
    return context - min(250000, context - headroom)


def live_settings(settings, *, allow_commands=False, long_context=False, shell_plugin=None):
    settings = json.loads(json.dumps(settings))
    settings['permission']['question'] = 'allow'
    settings['agent']['worker']['permission']['question'] = 'allow'
    if allow_commands:
        if not shell_plugin:
            raise ValueError('Command capability requires the controlled shell environment hook')
        settings['permission']['bash'] = 'allow'
        settings['agent']['worker']['permission']['bash'] = 'allow'
        settings['plugin'] = [shell_plugin]
    model_id = settings['model'].split('/', 1)[1]
    limits = settings['provider']['openai']['models'][model_id]['limit']
    limits['input'] = limits['context']  # Truthful model-context input upper bound, not a smaller capacity claim.
    if long_context:
        settings['compaction'].pop('reserved', None)
    else:
        settings['compaction']['reserved'] = compaction_reserved(limits)
    return settings


def _cancellation_observation_child():
    payload = json.load(sys.stdin.buffer)
    api = NativeClient(payload['url'], '', payload['directory'])
    api.authorization = payload['authorization']
    session = payload['session_id']
    if payload['operation'] == 'status':
        status = api.request('GET', '/session/status').get(session, {'type': 'idle'})['type']
        json.dump({'result': status}, sys.stdout)
        return
    if payload['operation'] == 'shutdown_idle':
        json.dump({'result': api._cancellation_shutdown_idle(session)}, sys.stdout)
        return
    if payload['operation'] == 'message_absent':
        json.dump({'result': api._message_absent(session, payload['message_id'])}, sys.stdout)
        return
    if payload['operation'] == 'unsent_snapshot':
        json.dump({'result': api._cancellation_unsent_snapshot(session, payload['message_id'])}, sys.stdout)
        return
    if payload['operation'] != 'snapshot':
        raise ValueError('Unsupported cancellation observation')
    key = (session, payload['message_id'])
    if payload['dispatch'] is not None:
        api.dispatch_context[key] = payload['dispatch']
    if payload['idle'] is not None:
        api.idle_unfinished[key] = tuple(payload['idle'])
    result = api.snapshot(*key, bounded_cancellation=True)
    json.dump({'result': result, 'idle': api.idle_unfinished.get(key),
               'idle_invalidated': key in api.restored_idle_requests}, sys.stdout)


if __name__ == '__main__' and sys.argv[1:] == ['--cancellation-observation']:
    _cancellation_observation_child()
