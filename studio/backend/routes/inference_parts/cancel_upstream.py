# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Cancelling runs and talking to llama-server: the cancel registry, client disconnects, non-streaming cancellation, the llama-server upstream with respawn, and daemon workers.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# Cancel registry: proxies can swallow client aborts, so POST /inference/cancel looks up here.
_CANCEL_REGISTRY: dict[str, set[threading.Event]] = {}
_CANCEL_LOCK = threading.Lock()

# Cancels arriving before registration are stashed and replayed within the TTL.
_PENDING_CANCELS: dict[str, float] = {}
_PENDING_CANCEL_TTL_S = 30.0


def _account_cancel_key(key):
    # Tuples cannot collide with the legacy string ids of one-account installs.
    if account_access.managed_account():
        return current_account_id(), key
    return key


# Ganjalf: the keys a Stop named, so a stream that then ends cleanly is still told apart from one
# that finished (agent_trace.end_turn). Kept a while, then forgotten.
_RECENT_CANCELS: dict[object, float] = {}
_RECENT_CANCEL_TTL_S = 900.0


def mark_client_gone(event) -> None:
    """Ganjalf: the client went away (tab closed, page reloaded) rather than pressing Stop. A plan run
    in the foreground reads it as interrupted and resumable, not as stopped by the user (QA B-025)."""
    try:
        event.ganjalf_client_gone = True
    except Exception:  # noqa: BLE001 -- an event that takes no attribute just loses the hint
        pass


def mark_stop_requested(event) -> None:
    """Ganjalf: an explicit Stop (POST /inference/cancel) named this request."""
    try:
        event.ganjalf_stop_requested = True
    except Exception:  # noqa: BLE001
        pass


def _prune_pending(now: float) -> None:
    for k in [k for k, ts in _PENDING_CANCELS.items() if now - ts > _PENDING_CANCEL_TTL_S]:
        _PENDING_CANCELS.pop(k, None)
    for k in [k for k, ts in _RECENT_CANCELS.items() if now - ts > _RECENT_CANCEL_TTL_S]:
        _RECENT_CANCELS.pop(k, None)


def _was_cancelled(cancel_id) -> bool:
    """Whether a Stop named this cancel id lately."""
    if not cancel_id:
        return False
    with _CANCEL_LOCK:
        return _account_cancel_key(cancel_id) in _RECENT_CANCELS


class _TrackedCancel:
    """track one event in both cancellation and active-generation registries."""

    def __init__(
        self,
        event: threading.Event,
        *keys,
        thread_id = None,
        run_id = None,
        model = None,
        kind = "chat",
        track_run = True,
        external = False,
    ):
        self.event = event
        self.keys = tuple(_account_cancel_key(k) for k in keys if k)
        # kind avoids calling embeddings and raw completions chats in the swap prompt.
        # track_run=False adds cancel keys to a run recorded by another tracker.
        self._active = (
            active_generations.ActiveGeneration(
                event,
                thread_id = thread_id,
                run_id = run_id,
                model = model,
                kind = kind,
                external = external,
            )
            if track_run
            else None
        )
        self._slot = None

    @classmethod
    def for_payload(
        cls,
        event: threading.Event,
        payload,
        *keys,
        external = False,
    ):
        return cls(
            event,
            *keys,
            thread_id = getattr(payload, "thread_id", None),
            run_id = getattr(payload, "generation_run_id", None),
            model = getattr(payload, "model", None),
            external = external,
        )

    def __enter__(self):
        # keep registration and pending-cancel consumption atomic with concurrent cancellation.
        should_cancel = False
        with _CANCEL_LOCK:
            for k in self.keys:
                _CANCEL_REGISTRY.setdefault(k, set()).add(self.event)
            now = time.monotonic()
            _prune_pending(now)
            for k in self.keys:
                if k and _PENDING_CANCELS.pop(k, None) is not None:
                    should_cancel = True
        if self._active is not None:
            self._active.__enter__()
            self._slot = routed_slot.get()
            if self._slot is not None:
                with model_slots.lock:
                    self._slot.generations.add(self.event)
        if should_cancel:
            self.event.set()
        return self.event

    def __exit__(self, *exc):
        with _CANCEL_LOCK:
            for k in self.keys:
                bucket = _CANCEL_REGISTRY.get(k)
                if bucket is None:
                    continue
                bucket.discard(self.event)
                if not bucket:
                    _CANCEL_REGISTRY.pop(k, None)
        if self._active is not None:
            self._active.__exit__(*exc)
        if self._slot is not None:
            with model_slots.lock:
                self._slot.generations.discard(self.event)
            self._slot = None
        return False


def _cancel_by_keys(keys) -> int:
    """Only cancel_id is unique per run; session and completion ids repeat, so they are not stashed."""
    if not keys:
        return 0
    events: set[threading.Event] = set()
    with _CANCEL_LOCK:
        _prune_pending(time.monotonic())
        for k in keys:
            bucket = _CANCEL_REGISTRY.get(_account_cancel_key(k))
            if bucket:
                events.update(bucket)
    for ev in events:
        mark_stop_requested(ev)
        ev.set()
    return len(events)


def _cancel_by_cancel_id_or_stash(cancel_id: str) -> int:
    """Atomic lookup-or-stash; pairs with _TrackedCancel.__enter__ to
    close the TOCTOU race."""
    cancel_id = _account_cancel_key(cancel_id)
    now = time.monotonic()
    events: set[threading.Event] = set()
    with _CANCEL_LOCK:
        _prune_pending(now)
        _RECENT_CANCELS[cancel_id] = now
        bucket = _CANCEL_REGISTRY.get(cancel_id)
        if bucket:
            events.update(bucket)
        else:
            _PENDING_CANCELS[cancel_id] = now
    for ev in events:
        mark_stop_requested(ev)
        ev.set()
    return len(events)


async def _await_cancel_then_close(cancel_event, resp) -> None:
    """Polls the threading.Event so /cancel can close resp during prefill, before any SSE chunk arrives."""
    try:
        while not cancel_event.is_set():
            await asyncio.sleep(0.05)
        try:
            await resp.aclose()
        except Exception:
            pass
    except asyncio.CancelledError:
        return


async def _await_disconnect_then_close(request, resp, cancel_event) -> None:
    """Sets cancel_event first so the streamer's RemoteProtocolError handler sees cancellation."""
    try:
        while not await request.is_disconnected():
            await asyncio.sleep(0.1)
        mark_client_gone(cancel_event)
        cancel_event.set()
        try:
            await resp.aclose()
        except Exception as e:
            logger.debug("Failed to close response on disconnect: %s", e)
    except asyncio.CancelledError:
        return


async def _await_disconnect_then_cancel(request, cancel_event) -> None:
    """Set ``cancel_event`` when a same-task local stream disconnects."""
    try:
        while not await request.is_disconnected():
            await asyncio.sleep(0.1)
        mark_client_gone(cancel_event)
        cancel_event.set()
    except asyncio.CancelledError:
        return


async def _await_disconnect_then_cancel_task(request, task: asyncio.Task) -> None:
    """Cancel one outbound request when its client disconnects."""
    try:
        while not await request.is_disconnected():
            await asyncio.sleep(0.1)
        task.cancel()
    except asyncio.CancelledError:
        return


async def _await_stt_disconnect_then_cancel(request, sidecar, cancel_event) -> None:
    """Cancel this sidecar request, including a model load still starting."""
    try:
        while not await request.is_disconnected():
            await asyncio.sleep(0.1)
        await asyncio.to_thread(sidecar.cancel_transcription, cancel_event)
    except asyncio.CancelledError:
        return


def _cancelable_nonstreaming_client() -> httpx.AsyncClient:
    return gated_async_client(
        limits = httpx.Limits(max_connections = 1, max_keepalive_connections = 0),
        trust_env = False,
        verify = _local_ssl_context(),
    )


def _llama_stream_client() -> httpx.AsyncClient:
    return gated_async_client(
        timeout = _llama_streaming_generation_timeout(),
        limits = httpx.Limits(max_keepalive_connections = 0),
        trust_env = False,
        verify = _local_ssl_context(),
    )


class _NonStreamingRequestCancelled(Exception):
    """Internal signal for an expected non-streaming cancel/disconnect."""

    __slots__ = ()


def _raise_if_nonstreaming_request_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _NonStreamingRequestCancelled("Request cancelled.")


async def _await_cancel_or_disconnect_then_close_client(
    *, cancel_event, request: Optional[Request], client: httpx.AsyncClient
) -> None:
    """Per-request client so closing it aborts a blocked call without touching the shared pooled client."""
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            if request is not None and await request.is_disconnected():
                if cancel_event is not None:
                    mark_client_gone(cancel_event)
                    cancel_event.set()
                break
            await asyncio.sleep(0.1)
        try:
            await client.aclose()
        except Exception:
            pass
    except asyncio.CancelledError:
        return


async def _stop_local_disconnect_cancel_watcher(
    watcher, timeout_s: float = _TEARDOWN_TASK_STOP_TIMEOUT_S
) -> None:
    # is_disconnected() can swallow cancel(); retry within a bounded wait.
    deadline = time.monotonic() + timeout_s
    done = set()
    while not done:
        watcher.cancel()
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            break
        done, _pending = await asyncio.wait(
            {watcher}, timeout = min(remaining_s, _TEARDOWN_TASK_RECANCEL_S)
        )
    if not done:
        # Avoid 'Task exception was never retrieved' after we stop waiting.
        watcher.add_done_callback(_discard_task_outcome)
        return
    try:
        watcher.result()
    except (asyncio.CancelledError, Exception):
        pass


def _is_lost_upstream_connection(exc) -> bool:
    # Timeouts can leave a healthy server decoding; retrying would duplicate that work.
    return isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError))


async def _passthrough_retry_url(
    llama_backend,
    exc,
    path: str = "/v1/chat/completions",
):
    recover = getattr(llama_backend, "_maybe_recover_from_mtp_crash", None)
    if recover is not None and recover(exc):
        return None
    # Other callers must also defer to the MTP fallback already reloading without MTP.
    if getattr(llama_backend, "_mtp_runtime_fallback_in_progress", False):
        return None
    respawn = getattr(llama_backend, "_respawn_if_dead", None)
    if respawn is None or not await asyncio.to_thread(respawn):
        return None
    logger.warning("llama-server was unreachable; respawned it and retrying %s", path)
    return f"{llama_backend.base_url}{path}"


# Retain recovery tasks after their requests leave; asyncio holds only weak references.
_LLAMA_RESPAWN_TASKS: set = set()
# Strong refs: a message_start count outlives a response that never starts streaming.
_PENDING_INPUT_TOKEN_COUNTS: set = set()


class _LlamaUpstream:
    """Per-request transport: one respawn, with URL and key refreshed together."""

    def __init__(
        self,
        llama_backend,
        path: str,
        *,
        cancel_event = None,
        request: Optional[Request] = None,
    ):
        self._backend = llama_backend
        self._path = path
        self._request = request
        if cancel_event is None and request is not None:
            cancel_event = threading.Event()
        self.cancel_event = cancel_event
        self._base_url = llama_backend.base_url
        self.url = f"{self._base_url}{path}"
        self.headers = _openai_passthrough_upstream_headers(llama_backend = llama_backend)
        self.first_token_deadline = None
        self.client = None
        self._watcher = None
        self._respawn_spent = False

    def may_respawn(self, exc) -> bool:
        return not self._respawn_spent and _is_lost_upstream_connection(exc)

    async def retarget_after_respawn(
        self,
        exc,
        cancel_event = None,
        request = None,
    ) -> Optional[bool]:
        """Relaunch and retarget; False when ``exc`` stands, None when the caller cancels."""
        if not self.may_respawn(exc):
            return False
        if cancel_event is None:
            cancel_event = self.cancel_event
        if request is None:
            request = self._request
        if await _preheader_cancelled(cancel_event, request):
            return None
        self._respawn_spent = True
        recovery = asyncio.create_task(_passthrough_retry_url(self._backend, exc, self._path))
        _LLAMA_RESPAWN_TASKS.add(recovery)
        recovery.add_done_callback(_LLAMA_RESPAWN_TASKS.discard)
        recovery.add_done_callback(_discard_task_outcome)
        # Cancellation releases this request without cancelling or waiting for the reload.
        while True:
            if await _preheader_cancelled(cancel_event, request):
                return None
            if recovery.done():
                break
            await asyncio.wait({recovery}, timeout = _STREAM_DISCONNECT_POLL_TIMEOUT_S)
        url = recovery.result()
        if url is None:
            return False
        self._base_url = url.removesuffix(self._path)
        self.url = url
        self.headers = _openai_passthrough_upstream_headers(llama_backend = self._backend)
        return True

    def build_request(self, client: httpx.AsyncClient, body) -> httpx.Request:
        return client.build_request("POST", self.url, json = body, headers = self.headers)

    def dispatch_stream(self, client: httpx.AsyncClient, body, cancel_event, request, **kwargs):
        return asyncio.create_task(self.send_stream(client, body, cancel_event, request, **kwargs))

    async def stream_response(
        self,
        client: httpx.AsyncClient,
        body,
        cancel_event,
        request,
        *,
        announce_dispatch: bool = False,
    ):
        """Yield recovery heartbeats, then the caller-owned response; close before the client.
        ``announce_dispatch`` first yields _LLAMA_STREAM_DISPATCHED once the send is under way."""
        send_task = self.dispatch_stream(client, body, cancel_event, request)
        try:
            if announce_dispatch:
                yield _LLAMA_STREAM_DISPATCHED
            while not send_task.done():
                done, _ = await asyncio.wait(
                    {send_task}, timeout = _OPENAI_PASSTHROUGH_PENDING_RESPONSE_KEEPALIVE_S
                )
                if not done and self._respawn_spent:
                    yield _LLAMA_STREAM_KEEPALIVE
            resp = send_task.result()
            send_task = None  # The route now owns the response and closes it.
            yield resp
        finally:
            await _aclose_send_task(send_task)

    async def send_stream(
        self, client: httpx.AsyncClient, body, cancel_event, request, **kwargs
    ) -> Optional[httpx.Response]:
        while True:
            self.first_token_deadline = start_first_token_wait(_first_token_timeout_s())
            try:
                return await _send_stream_with_preheader_cancel(
                    client,
                    self.build_request(client, body),
                    cancel_event,
                    request = request,
                    **kwargs,
                )
            except httpx.RequestError as exc:
                recovered = await self.retarget_after_respawn(exc, cancel_event, request)
                if recovered is None:
                    from core.inference.llama_keepwarm import mark_response_failed
                    mark_response_failed(getattr(request, "scope", None))
                    return None
                if not recovered:
                    raise

    async def __aenter__(self):
        self.client = _cancelable_nonstreaming_client()
        if self.cancel_event is not None:
            self._watcher = asyncio.create_task(
                _await_cancel_or_disconnect_then_close_client(
                    cancel_event = self.cancel_event,
                    request = self._request,
                    client = self.client,
                )
            )
        return self

    async def __aexit__(self, *_exc_info) -> bool:
        # Re-enterable: a later ``async with`` gets a fresh client but keeps the spent respawn.
        client, watcher, self.client, self._watcher = self.client, self._watcher, None, None
        try:
            if watcher is not None:
                try:
                    await _stop_local_disconnect_cancel_watcher(watcher)
                except Exception:
                    pass
        finally:
            try:
                await client.aclose()
            except Exception:
                pass
        return False

    async def post(
        self,
        body,
        *,
        timeout,
        path: Optional[str] = None,
    ) -> httpx.Response:
        while True:
            _raise_if_nonstreaming_request_cancelled(self.cancel_event)
            url = self.url if path is None else f"{self._base_url}{path}"
            try:
                resp = await self.client.post(url, json = body, headers = self.headers, timeout = timeout)
            # RuntimeError: a POST sent after the watcher already closed the client.
            except (httpx.RequestError, RuntimeError) as exc:
                _raise_if_nonstreaming_request_cancelled(self.cancel_event)
                if isinstance(exc, httpx.RequestError):
                    recovered = await self.retarget_after_respawn(exc)
                    if recovered is None:
                        raise _NonStreamingRequestCancelled("Request cancelled.") from exc
                    if recovered:
                        continue
                raise
            _raise_if_nonstreaming_request_cancelled(self.cancel_event)
            return resp


@asynccontextmanager
async def _monitored_llama_call(llama_backend, path: str, *, request, monitor_id, model, kind):
    upstream = _LlamaUpstream(llama_backend, path, cancel_event = threading.Event(), request = request)
    tracker = _TrackedCancel(upstream.cancel_event, model = model, kind = kind)
    tracker.__enter__()
    # Must stay the last statement before the try that decrements it.
    _direct_llama_request_started()
    try:
        async with upstream:
            yield upstream
    except _NonStreamingRequestCancelled as exc:
        api_monitor.finish(monitor_id, "cancelled")
        raise _openai_admission_http_exception(exc, status_code = 499)
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except Exception as exc:
        api_monitor.fail(monitor_id, _friendly_error(exc))
        raise
    finally:
        # Nested so a close-time failure still unregisters; a phantom entry 409s swaps.
        try:
            _direct_llama_request_finished()
        finally:
            tracker.__exit__(None, None, None)


async def _drain_pending_worker(worker, cancel_event) -> None:
    """Cancelling the task does not stop the thread, so re-set the cancel flag and wait for it to return."""
    if worker is None:
        return
    if cancel_event is not None:
        cancel_event.set()
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            continue
        except Exception:
            break
    if worker.done():
        try:
            worker.exception()
        except (asyncio.CancelledError, Exception):
            pass


def _settle_daemon_worker(future: "asyncio.Future", succeeded: bool, value) -> None:
    """Publish a daemon worker outcome unless its event loop has moved on."""
    if future.done():
        return
    if succeeded:
        future.set_result(value)
    else:
        future.set_exception(value)


def _start_daemon_worker(fn, *, name: str) -> "asyncio.Future":
    """Daemon, not to_thread's non-daemon executor, so a cancel-ignoring tool cannot block process exit."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    context = contextvars.copy_context()

    def _run() -> None:
        try:
            value = context.run(fn)
        except BaseException as exc:  # noqa: BLE001 - delivered to the awaiting request
            outcome = (False, exc)
        else:
            outcome = (True, value)
        try:
            loop.call_soon_threadsafe(_settle_daemon_worker, future, *outcome)
        except RuntimeError:
            pass  # the daemon may finish after process shutdown closed the loop

    try:
        threading.Thread(target = _run, name = name, daemon = True).start()
    except BaseException as exc:  # noqa: BLE001 - mirror executor submission failures
        future.set_exception(exc)
    return future


async def _run_blocking_generation(
    fn,
    cancel_event,
    *,
    name: str,
    daemon: bool = False,
):
    """Shielded so cancellation cannot end tracking early; daemon only for cancel-ignoring tool loops."""
    worker = (
        _start_daemon_worker(fn, name = name)
        if daemon
        else asyncio.create_task(asyncio.to_thread(fn))
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await _drain_pending_worker(worker, cancel_event)
        raise
