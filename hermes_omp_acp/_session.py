"""ACP session runtime: negotiation, callbacks, deadlines, and cancellation."""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
import tempfile
import threading
from collections.abc import AsyncGenerator, Coroutine, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.schema import (
    ClientCapabilities,
    DeniedOutcome,
    FileSystemCapabilities,
    Implementation,
    ReadTextFileResponse,
    RequestPermissionResponse,
    TextContentBlock,
)
from agent.runtime_cwd import resolve_agent_cwd

from ._files import _fs_read_text_file, _fs_write_text_file
from ._models import _as_mapping, _model_config_option, _model_selection_request, _session_model_ids
from ._process import (
    _SHUTDOWN_TIMEOUT,
    DEFAULT_STREAM_LIMIT_BYTES,
    _bounded_spawn_agent_process,
    _build_subprocess_env,
    _drain_stderr,
    _EOFReader,
    _FrameLimitError,
    _kill_process,
    _process_exit_error,
    _resolve_args,
    _resolve_command,
    _resolve_stream_limit_bytes,
    _StderrDiagnostics,
    _wait_for_stderr,
)
from .errors import ACPCancelledError, ACPError, ACPTimeoutError, FailureKind, _safe_cause, _safe_detail
from .mcp import load_mcp_servers

_CANCEL_SEND_TIMEOUT = 0.25
_CANCEL_CONFIRM_TIMEOUT = 0.5


def _validate_protocol_version(initialize_result: Any) -> None:
    version = _as_mapping(initialize_result).get("protocolVersion")
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ACPError(
            f"Unsupported OMP ACP protocol version {version!r}; supported version is {PROTOCOL_VERSION}.",
            phase="initialize",
            method="initialize",
            prompt_dispatched=False,
        )


def _validate_mcp_transports(mcp_servers: list[dict], initialize_result: Any) -> None:
    agent_capabilities = _as_mapping(_as_mapping(initialize_result).get("agentCapabilities"))
    mcp_capabilities = _as_mapping(agent_capabilities.get("mcpCapabilities"))
    unsupported = {
        server["type"]
        for server in mcp_servers
        if server.get("type") in {"http", "sse"}
        and mcp_capabilities.get(server["type"]) is not True
    }
    if unsupported:
        transports = ", ".join(sorted(unsupported))
        raise ACPError(
            f"OMP ACP agent does not support configured MCP transport(s): {transports}. "
            "The agent must advertise support during initialize.",
            phase="initialize",
            method="initialize",
            prompt_dispatched=False,
            failure_kind="deterministic",
        )


def _disarm_deadline(deadline: asyncio.Timeout) -> None:
    """Keep a received result once only the separately bounded teardown remains."""
    if not deadline.expired():
        deadline.reschedule(None)


def _request_phase(method: str) -> str:
    if method == "initialize":
        return "initialize"
    if method == "session/new":
        return "session"
    if method == "session/prompt":
        return "prompt"
    if method.startswith("session/set_"):
        return "model_selection"
    return "rpc"


def _failure_kind(method: str, cause: BaseException, prompt_dispatched: bool | None) -> FailureKind:
    if isinstance(cause, RequestError):
        return "deterministic"
    if method == "session/prompt" and prompt_dispatched is not False:
        return "outcome_unknown"
    current: BaseException | None = cause
    while current is not None:
        if isinstance(current, RequestError) or isinstance(current, FileNotFoundError):
            return "deterministic"
        if isinstance(current, (TimeoutError, ConnectionError, OSError)):
            return "pre_dispatch_transport"
        current = current.__cause__ or current.__context__
    return "deterministic"


@dataclass
class _RequestContext:
    phase: str = "startup"
    method: str | None = None
    prompt_dispatched: bool | None = False
    loop: asyncio.AbstractEventLoop | None = None
    task: asyncio.Task[Any] | None = None
    process: asyncio.subprocess.Process | None = None
    connection: Any = None
    session_id: str | None = None
    prompt_task: asyncio.Task[Any] | None = None
    cancel_task: asyncio.Task[Any] | None = None
    cancel_requested: bool = False


class _SessionCallbacks:
    def __init__(
        self,
        cwd: str,
        *,
        allow_file_requests: bool,
        request_context: _RequestContext,
    ):
        self.cwd = cwd
        self.allow_file_requests = allow_file_requests
        self.request_context = request_context
        # File work runs off the event loop; keep it in request order.
        self._file_lock = asyncio.Lock()
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.expected_model: str | None = None
        self.replacement_model: str | None = None
        self.model_replaced = asyncio.Event()
        self._raw_method: str | None = None
        self._raw_request_id: int | str | None = None
        self._raw_response: Mapping[str, Any] | None = None

    def expect_raw_result(self, method: str) -> None:
        """Retain the wire result of the next request, before SDK model validation."""
        self._raw_method = method
        self._raw_request_id = None
        self._raw_response = None

    def take_raw_result(self) -> Any:
        response, self._raw_response, self._raw_method = self._raw_response, None, None
        if response is None or response.get("id") != self._raw_request_id:
            return None
        return response.get("result")

    def observe(self, event: StreamEvent) -> None:
        if self._raw_method is not None:
            if (
                event.direction == StreamDirection.OUTGOING
                and event.message.get("method") == self._raw_method
            ):
                self._raw_request_id = event.message.get("id")
            elif (
                event.direction == StreamDirection.INCOMING
                and "method" not in event.message
                and "id" in event.message
                and "result" in event.message
            ):
                # Only the expected request is outstanding. Retain at most one frame,
                # including a response observed before the outgoing drain ends.
                if (
                    self._raw_response is None
                    or event.message["id"] == self._raw_request_id
                ):
                    self._raw_response = event.message
        # ACP's observer runs after the JSON-RPC frame has been drained to stdin.
        if (
            event.direction == StreamDirection.OUTGOING
            and event.message.get("method") == "session/prompt"
        ):
            self.request_context.prompt_dispatched = True
            return
        # The SDK dispatches callbacks in background tasks. Ingest updates on
        # receipt so a prompt response cannot overtake its final text chunks.
        if event.direction != StreamDirection.INCOMING or event.message.get("method") != "session/update":
            return
        params = _as_mapping(event.message.get("params"))
        update_data = _as_mapping(params.get("update"))
        kind = str(update_data.get("sessionUpdate") or update_data.get("session_update") or "").strip()
        if kind == "config_option_update":
            self._check_model(update_data)
            return
        content = _as_mapping(update_data.get("content"))
        text = str(content.get("text") or "")
        if not text:
            return
        if kind == "agent_message_chunk":
            self.text_parts.append(text)
        elif kind == "agent_thought_chunk":
            self.reasoning_parts.append(text)

    def _check_model(self, update: Mapping[str, Any]) -> None:
        """Latch the first switch away from the selected model, even if OMP reverts it."""
        if self.expected_model is None or self.replacement_model is not None:
            return
        current = (_model_config_option(update) or {}).get("currentValue")
        if current is not None and current != self.expected_model:
            self.replacement_model = str(current)
            self.model_replaced.set()

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        # The synchronous stream observer has already consumed this update.
        return None

    async def request_permission(self, **kwargs: Any) -> RequestPermissionResponse:
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    def _ensure_file_access(self, method: str) -> None:
        if not self.allow_file_requests:
            raise RequestError.method_not_found(method)

    async def read_text_file(
        self,
        path: str,
        session_id: str,
        limit: int | None = None,
        line: int | None = None,
        **kwargs: Any,
    ) -> ReadTextFileResponse:
        self._ensure_file_access("fs/read_text_file")
        try:
            async with self._file_lock:
                result = await asyncio.to_thread(
                    _fs_read_text_file, {"path": path, "line": line, "limit": limit}, self.cwd,
                )
        except Exception as exc:
            raise RequestError(-32602, str(exc)) from exc
        return ReadTextFileResponse(content=result["content"])

    async def write_text_file(
        self,
        content: str,
        path: str,
        session_id: str,
        **kwargs: Any,
    ) -> None:
        self._ensure_file_access("fs/write_text_file")
        try:
            async with self._file_lock:
                await asyncio.to_thread(_fs_write_text_file, {"path": path, "content": content}, self.cwd)
        except Exception as exc:
            raise RequestError(-32602, str(exc)) from exc

    async def create_terminal(self, **kwargs: Any) -> None:
        raise RequestError.method_not_found("terminal/create")

    async def terminal_output(self, **kwargs: Any) -> None:
        raise RequestError.method_not_found("terminal/output")

    async def release_terminal(self, **kwargs: Any) -> None:
        raise RequestError.method_not_found("terminal/release")

    async def wait_for_terminal_exit(self, **kwargs: Any) -> None:
        raise RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(self, **kwargs: Any) -> None:
        raise RequestError.method_not_found("terminal/kill")


@dataclass
class _SessionState:
    connection: Any
    session: Mapping[str, Any]
    callbacks: _SessionCallbacks
    process: asyncio.subprocess.Process
    stderr_task: asyncio.Task[None] | None
    stderr_tail: _StderrDiagnostics
    request_context: _RequestContext
    stdout: _EOFReader


class ACPRuntime:
    """Owns all ACP process, session, and concurrency state for one client."""

    def __init__(
        self,
        *,
        acp_command: str | None = None,
        acp_args: list[str] | None = None,
        acp_cwd: str | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        mcp_enabled: bool = True,
        inherit_credentials: bool = True,
        stream_limit_bytes: int = DEFAULT_STREAM_LIMIT_BYTES,
    ):
        self._stream_limit_bytes = _resolve_stream_limit_bytes(stream_limit_bytes)
        self._acp_command = acp_command or command or _resolve_command()
        self._acp_args = list(
            acp_args if acp_args is not None else args if args is not None else _resolve_args()
        )
        self._acp_cwd = str(Path(acp_cwd).resolve()) if acp_cwd else None
        self._mcp_enabled = mcp_enabled
        self._inherit_credentials = inherit_credentials
        self._is_closed = False
        self._active_processes: set[asyncio.subprocess.Process] = set()
        self._active_tasks: dict[
            asyncio.Task[Any],
            tuple[asyncio.AbstractEventLoop, int, _RequestContext],
        ] = {}
        self._active_lock = threading.Lock()
        self._generation = 0

    @property
    def is_closed(self) -> bool:
        return self._is_closed

    def _begin_session(self, request_context: _RequestContext) -> tuple[asyncio.Task[Any], int]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("OMP ACP sessions require an asyncio task.")
        loop = asyncio.get_running_loop()
        request_context.loop = loop
        request_context.task = task
        with self._active_lock:
            generation = self._generation
            self._active_tasks[task] = (loop, generation, request_context)
        return task, generation

    def _register_process(
        self,
        process: asyncio.subprocess.Process,
        generation: int,
        request_context: _RequestContext,
    ) -> None:
        task = asyncio.current_task()
        if task is None:
            _kill_process(process)
            raise RuntimeError("OMP ACP sessions require an asyncio task.")
        with self._active_lock:
            stale = generation != self._generation
            self._active_processes.add(process)
            self._active_tasks[task] = (
                request_context.loop or asyncio.get_running_loop(),
                generation,
                request_context,
            )
            request_context.process = process
            if stale:
                request_context.cancel_requested = True
            else:
                self._is_closed = False
        if stale or request_context.cancel_requested:
            raise asyncio.CancelledError

    def _finish_session(self, task: asyncio.Task[Any], process: asyncio.subprocess.Process | None) -> None:
        with self._active_lock:
            if process is not None:
                self._active_processes.discard(process)
            self._active_tasks.pop(task, None)
            if not self._active_processes:
                self._is_closed = True

    def _request_cancel(self, context: _RequestContext) -> None:
        if context.cancel_requested:
            return
        context.cancel_requested = True
        prompt_task = context.prompt_task
        if (
            context.phase == "prompt"
            and context.session_id
            and context.connection is not None
            and prompt_task is not None
            and not prompt_task.done()
        ):
            context.cancel_task = asyncio.create_task(self._cancel_prompt(context))
            return
        if context.process is None:
            # Do not cancel SDK __aenter__ before it returns its process handle;
            # _register_process observes this flag and exits through bounded cleanup.
            return
        self._cancel_owner_task(context)

    async def _notify_prompt_cancel(self, context: _RequestContext) -> bool:
        try:
            await asyncio.wait_for(
                context.connection.cancel(context.session_id),
                timeout=_CANCEL_SEND_TIMEOUT,
            )
        except (Exception, asyncio.CancelledError):
            return False

        prompt_task = context.prompt_task
        if prompt_task is None:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(prompt_task), timeout=_CANCEL_CONFIRM_TIMEOUT)
        except (TimeoutError, asyncio.CancelledError):
            return False
        except Exception:
            # A terminal RPC error also confirms that the prompt has settled.
            return True
        return True

    async def _cancel_prompt(self, context: _RequestContext) -> None:
        if not await self._notify_prompt_cancel(context):
            self._cancel_owner_task(context)

    @staticmethod
    def _cancel_owner_task(context: _RequestContext) -> None:
        task = context.task
        if task is not None and not task.done():
            task.cancel()

    def _schedule_cancellation(
        self,
        requests: tuple[tuple[asyncio.AbstractEventLoop, _RequestContext], ...],
    ) -> None:
        for loop, context in requests:
            if loop.is_closed():
                continue
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._request_cancel, context)

    def cancel(self) -> None:
        """Cancel all active requests owned by this client; request timeouts stay local."""
        with self._active_lock:
            requests = tuple((loop, request) for loop, _, request in self._active_tasks.values())
        self._schedule_cancellation(requests)

    async def _request(
        self, state: _SessionState, method: str, awaitable: Coroutine[Any, Any, Any],
    ) -> Any:
        context = state.request_context
        context.phase = _request_phase(method)
        context.method = method
        if method == "session/prompt":
            context.prompt_dispatched = None

        async def guarded_request() -> Any:
            # Check inside the task, immediately before SDK registration: EOF
            # can arrive after _request schedules it but before it starts.
            if state.stdout.failure is not None:
                if method == "session/prompt":
                    context.prompt_dispatched = False
                raise state.stdout.failure
            return await awaitable

        response_task = asyncio.create_task(guarded_request())
        if method == "session/prompt":
            context.prompt_task = response_task
        exit_task = asyncio.create_task(state.process.wait())
        read_failure_task = asyncio.create_task(state.stdout.failure_ready.wait())
        model_replaced_task = asyncio.create_task(state.callbacks.model_replaced.wait())
        try:
            await asyncio.wait(
                (response_task, exit_task, read_failure_task, model_replaced_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if state.callbacks.replacement_model is not None and not context.cancel_requested:
                if not response_task.done():
                    # Stop the replacement model before it does more work.
                    await self._notify_prompt_cancel(context)
                raise ACPError(
                    f"OMP ACP switched to {state.callbacks.replacement_model!r} instead of requested model "
                    f"{state.callbacks.expected_model!r} during the prompt.",
                    phase="model_selection",
                    method=method,
                    prompt_dispatched=context.prompt_dispatched,
                    failure_kind="deterministic",
                )
            # The SDK resolves a preceding wire response before it reads EOF.
            # Prefer that result even when the EOF/exit waiter settles together.
            if response_task.done():
                result = response_task.result()
                if context.cancel_requested and method == "session/prompt":
                    raise ACPCancelledError(
                        "OMP ACP prompt was interrupted.",
                        phase=context.phase,
                        method=method,
                        prompt_dispatched=context.prompt_dispatched,
                    )
                return result
            if state.stdout.failure is not None:
                raise state.stdout.failure
            await _wait_for_stderr(state.stderr_task)
            raise _process_exit_error(state.process, state.stderr_tail)
        except asyncio.CancelledError as exc:
            if method == "session/prompt" and not context.cancel_requested and not response_task.done():
                # Native task cancellation and the request deadline are local
                # to this session. Notify its peer before abandoning the turn,
                # without changing the caller's cancellation/timeout exception.
                await self._notify_prompt_cancel(context)
            if context.cancel_requested:
                raise ACPCancelledError(
                    "OMP ACP request was interrupted.",
                    phase=context.phase,
                    method=method,
                    prompt_dispatched=context.prompt_dispatched,
                    cause=exc,
                ) from _safe_cause(exc)
            raise
        except Exception as exc:
            if context.cancel_requested and method == "session/prompt":
                raise ACPCancelledError(
                    "OMP ACP prompt was interrupted.",
                    phase=context.phase,
                    method=method,
                    prompt_dispatched=context.prompt_dispatched,
                    cause=exc,
                ) from _safe_cause(exc)
            if isinstance(exc, (ACPCancelledError, ACPError)):
                raise
            rpc_code = getattr(exc, "code", None)
            if type(rpc_code) is not int:
                rpc_code = None
            if state.stdout.failure is not None and not isinstance(exc, _FrameLimitError):
                # Pipe EOF is not process exit. Give child teardown and stderr
                # collection one shared 500ms grace (the existing stderr budget),
                # even when stderr has already closed. asyncio's loop clock is
                # monotonic; a live peer cannot extend this diagnostic deadline.
                deadline = asyncio.get_running_loop().time() + 0.5
                diagnostics: list[asyncio.Task[Any]] = [exit_task]
                if state.stderr_task is not None:
                    diagnostics.append(state.stderr_task)
                # EOF is already the primary failure: a caller deadline during
                # enrichment must not replace it. Explicit cancellation still
                # takes precedence, including when it interrupts this wait.
                with suppress(asyncio.CancelledError):
                    await asyncio.wait(
                        diagnostics,
                        timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                    )
                if context.cancel_requested:
                    raise ACPCancelledError(
                        "OMP ACP request was interrupted.",
                        phase=context.phase,
                        method=method,
                        prompt_dispatched=context.prompt_dispatched,
                        cause=exc,
                    ) from _safe_cause(exc)
            message = f"OMP ACP {context.phase} ({method}) failed"
            if isinstance(exc, _FrameLimitError):
                message += (
                    f": incoming frame exceeds stream_limit_bytes={self._stream_limit_bytes}. "
                    "Increase plugins.entries.omp-acp-provider.settings.stream_limit_bytes "
                    "or HERMES_OMP_ACP_STREAM_LIMIT_BYTES for legitimate large messages, "
                    "then restart Hermes or its gateway. Request timeout is a separate control."
                )
            elif state.process.returncode is None:
                message += f": {_safe_cause(exc)}"
            if rpc_code is not None:
                message += f" (RPC code {rpc_code})"
            if state.process.returncode is not None:
                if state.stdout.failure is None or isinstance(exc, _FrameLimitError):
                    await _wait_for_stderr(state.stderr_task)
                message += f": {_process_exit_error(state.process, state.stderr_tail)}"
            raise ACPError(
                message,
                phase=context.phase,
                method=method,
                rpc_code=rpc_code,
                exit_code=state.process.returncode,
                prompt_dispatched=context.prompt_dispatched,
                failure_kind=_failure_kind(method, exc, context.prompt_dispatched),
                cause=exc,
            ) from _safe_cause(exc)
        finally:
            if context.prompt_task is response_task:
                context.prompt_task = None
            tasks = (response_task, exit_task, read_failure_task, model_replaced_task)
            for pending in tasks:
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Also close an SDK coroutine whose guarded task never started.
            awaitable.close()

    @asynccontextmanager
    async def _session(
        self,
        *,
        cwd: str | None = None,
        allow_file_requests: bool = True,
        request_context: _RequestContext | None = None,
    ) -> AsyncGenerator[_SessionState, None]:
        request_context = request_context or _RequestContext()
        try:
            mcp_servers = load_mcp_servers(enabled=self._mcp_enabled) if allow_file_requests else []
        except Exception as exc:
            detail = _safe_detail(str(exc))
            raise ACPError(
                f"Invalid OMP ACP configuration: {detail}",
                phase="configuration",
                prompt_dispatched=False,
                failure_kind="deterministic",
                cause=exc,
            ) from _safe_cause(exc)
        # Hermes caches clients across sessions, so resolve its workspace per session.
        cwd = cwd or self._acp_cwd or str(resolve_agent_cwd().resolve())
        task, generation = self._begin_session(request_context)
        process: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[None] | None = None
        stderr_tail = _StderrDiagnostics()
        callbacks = _SessionCallbacks(
            cwd,
            allow_file_requests=allow_file_requests,
            request_context=request_context,
        )
        try:
            try:
                async with _bounded_spawn_agent_process(
                    callbacks,
                    self._acp_command,
                    *self._acp_args,
                    env=_build_subprocess_env(inherit_credentials=self._inherit_credentials),
                    cwd=cwd,
                    transport_kwargs={
                        "stderr": aio_subprocess.PIPE,
                        "shutdown_timeout": _SHUTDOWN_TIMEOUT,
                        "limit": self._stream_limit_bytes,
                    },
                    use_unstable_protocol=True,
                    observers=[callbacks.observe],
                ) as (connection, spawned_process, stdout):
                    process = cast(asyncio.subprocess.Process, spawned_process)
                    request_context.connection = connection
                    self._register_process(process, generation, request_context)
                    if process.stderr is not None:
                        stderr_task = asyncio.create_task(_drain_stderr(process.stderr, stderr_tail))
                    state = _SessionState(
                        connection=connection,
                        session={},
                        callbacks=callbacks,
                        process=process,
                        stderr_task=stderr_task,
                        stderr_tail=stderr_tail,
                        request_context=request_context,
                        stdout=stdout,
                    )
                    callbacks.expect_raw_result("initialize")
                    initialize_result = await self._request(
                        state,
                        "initialize",
                        connection.initialize(
                            protocol_version=PROTOCOL_VERSION,
                            client_capabilities=ClientCapabilities(
                                fs=FileSystemCapabilities(read_text_file=True, write_text_file=True)
                            ),
                            client_info=Implementation(
                                name="hermes-agent",
                                title="Hermes Agent",
                                version="0.0.0",
                            ),
                        ),
                    )
                    # SDK model validation coerces strings/bools/floats to int.
                    # Check the correlated wire result instead, outside observe:
                    # the SDK logs and suppresses observer exceptions.
                    _validate_protocol_version(callbacks.take_raw_result())
                    _validate_mcp_transports(mcp_servers, initialize_result)
                    session = await self._request(
                        state,
                        "session/new",
                        connection.new_session(cwd=cwd, mcp_servers=mcp_servers),
                    )
                    session_data = _as_mapping(session)
                    if not str(session_data.get("sessionId") or "").strip():
                        raise ACPError(
                            "OMP ACP did not return a sessionId.",
                            phase="session",
                            method="session/new",
                            prompt_dispatched=False,
                            failure_kind="deterministic",
                        )
                    state.session = session_data
                    request_context.session_id = str(session_data["sessionId"])
                    yield state
            except FileNotFoundError as exc:
                raise ACPError(
                    "Could not start the configured OMP ACP executable.",
                    phase="launch",
                    prompt_dispatched=False,
                    failure_kind="deterministic",
                    cause=exc,
                ) from _safe_cause(exc)
            except ACPError:
                raise
            except (RuntimeError, ValueError) as exc:
                detail = str(_safe_cause(exc))
                raise ACPError(
                    f"OMP ACP setup failed: {detail}",
                    phase=request_context.phase,
                    method=request_context.method,
                    prompt_dispatched=request_context.prompt_dispatched,
                    failure_kind="deterministic",
                    cause=exc,
                ) from _safe_cause(exc)
        finally:
            cancel_task = request_context.cancel_task
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)
            self._finish_session(task, process)
            await _wait_for_stderr(stderr_task)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stderr_task

    async def run(self, prompt: str, model: str | None, timeout_seconds: float) -> tuple[str, str, str]:
        request_context = _RequestContext()
        try:
            async with asyncio.timeout(timeout_seconds) as deadline:
                async with self._session(request_context=request_context) as state:
                    requested_model = str(model or "").strip()
                    if requested_model:
                        request_context.phase = "model_selection"
                        request_context.method = None
                        request_context.prompt_dispatched = False
                        selection = _model_selection_request(state.session, requested_model)
                        if selection is None:
                            raise ACPError(
                                f"OMP ACP model {requested_model!r} is not offered by this session.",
                                phase="model_selection",
                                prompt_dispatched=False,
                                failure_kind="deterministic",
                            )
                        method, params = selection
                        if method == "session/set_config_option":
                            result = await self._request(
                                state,
                                method,
                                state.connection.set_config_option(
                                    config_id=params["configId"],
                                    session_id=params["sessionId"],
                                    value=params["value"],
                                ),
                            )
                        else:
                            state.callbacks.expect_raw_result(method)
                            await self._request(
                                state,
                                method,
                                state.connection.set_session_model(
                                    model_id=params["modelId"],
                                    session_id=params["sessionId"],
                                ),
                            )
                            # The SDK response model drops the returned model state.
                            result = state.callbacks.take_raw_result()
                        result_data = _as_mapping(result)
                        option = _model_config_option(result_data)
                        models = _as_mapping(result_data.get("models"))
                        selected_model = option.get("currentValue") if option else models.get("currentModelId")
                        if selected_model is not None and selected_model != requested_model:
                            raise ACPError(
                                f"OMP ACP selected {selected_model!r} instead of requested model "
                                f"{requested_model!r}.",
                                phase="model_selection",
                                method=method,
                                prompt_dispatched=False,
                                failure_kind="deterministic",
                            )
                        state.callbacks.expected_model = requested_model
                    prompt_response = await self._request(
                        state,
                        "session/prompt",
                        state.connection.prompt(
                            session_id=str(state.session["sessionId"]),
                            prompt=[TextContentBlock(type="text", text=prompt)],
                        ),
                    )
                    _disarm_deadline(deadline)
                    return (
                        "".join(state.callbacks.text_parts),
                        "".join(state.callbacks.reasoning_parts),
                        str(_as_mapping(prompt_response).get("stopReason") or ""),
                    )
        except (ACPError, ACPCancelledError) as exc:
            # Explicit safe causes do not stop Python from retaining the raw
            # implicit context. Remove it at the public runtime boundary.
            exc.__context__ = None
            raise
        except asyncio.CancelledError as exc:
            if request_context.cancel_requested:
                failure = ACPCancelledError(
                    "OMP ACP request was interrupted.",
                    phase=request_context.phase,
                    method=request_context.method,
                    prompt_dispatched=request_context.prompt_dispatched,
                    cause=exc,
                )
            else:
                raise
        except TimeoutError as exc:
            if request_context.cancel_requested:
                failure = ACPCancelledError(
                    "OMP ACP request was interrupted.",
                    phase=request_context.phase,
                    method=request_context.method,
                    prompt_dispatched=request_context.prompt_dispatched,
                    cause=exc,
                )
            else:
                failure_kind = (
                    "outcome_unknown"
                    if request_context.prompt_dispatched is not False
                    else "pre_dispatch_transport"
                )
                failure = ACPTimeoutError(
                    "Timed out waiting for OMP ACP response.",
                    phase=request_context.phase,
                    method=request_context.method,
                    prompt_dispatched=request_context.prompt_dispatched,
                    failure_kind=failure_kind,
                    cause=exc,
                )
        # Raise after leaving the handler so __context__ cannot retain a raw
        # transport/deadline exception behind the sanitized cause snapshot.
        raise failure

    async def list_models(self, timeout_seconds: float) -> list[str]:
        # OMP runs a project's extensions, hooks, and custom tools at startup
        # without asking. Listing models must not run code from the workspace.
        with tempfile.TemporaryDirectory(prefix="hermes-omp-acp-", ignore_cleanup_errors=True) as directory:
            return await self._list_models(str(Path(directory).resolve()), timeout_seconds)

    async def _list_models(self, cwd: str, timeout_seconds: float) -> list[str]:
        try:
            async with asyncio.timeout(timeout_seconds) as deadline:
                async with self._session(cwd=cwd, allow_file_requests=False) as state:
                    _disarm_deadline(deadline)
                    return _session_model_ids(state.session)
        except (ACPError, ACPCancelledError) as exc:
            exc.__context__ = None
            raise
        except TimeoutError as exc:
            failure = TimeoutError("Timed out waiting for OMP ACP response.")
            failure.__cause__ = _safe_cause(exc)
        raise failure

    def close(self) -> None:
        with self._active_lock:
            self._generation += 1
            requests = tuple((loop, request) for loop, _, request in self._active_tasks.values())
            self._is_closed = True
        self._schedule_cancellation(requests)
