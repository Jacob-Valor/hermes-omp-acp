"""OMP child process: launch settings, transport, stderr capture, and bounded teardown."""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import tempfile
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from typing import Any, cast

from acp import connect_to_agent
from acp.transports import spawn_stdio_transport

from .errors import _safe_cause, _safe_detail

logger = logging.getLogger(__name__)

# Command catalogs and tool results can exceed asyncio's default 64 KiB line limit.
DEFAULT_STREAM_LIMIT_BYTES = 16 * 1024 * 1024
_STDERR_LIMIT_BYTES = 8192
# SDK 0.9 closes stdin before its process wait; its drain/wait_closed steps are
# unbounded, so cap the whole manager exit and retain time for its normal grace.
_SHUTDOWN_TIMEOUT = 2.0
_STDIN_CLOSE_TIMEOUT = 0.5
_TERMINATE_TIMEOUT = 0.5
_PROCESS_REAP_TIMEOUT = 1.0
_MANAGER_SETTLE_TIMEOUT = 0.5


def _kill_process(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError, OSError):
        process.kill()


async def _terminate_and_reap(process: asyncio.subprocess.Process) -> None:
    wait_task = asyncio.create_task(process.wait())
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.terminate()
    try:
        await asyncio.wait_for(asyncio.shield(wait_task), timeout=_TERMINATE_TIMEOUT)
    except TimeoutError:
        _kill_process(process)
        try:
            await asyncio.wait_for(asyncio.shield(wait_task), timeout=_PROCESS_REAP_TIMEOUT)
        except TimeoutError as exc:
            raise RuntimeError("OMP ACP process did not exit after kill.") from exc
    finally:
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)


async def _exit_agent_process_manager(
    manager: Any,
    process: asyncio.subprocess.Process,
    exc_info: tuple[type[BaseException] | None, BaseException | None, Any],
    shutdown_timeout: float,
) -> BaseException | None:
    exit_task = asyncio.create_task(manager.__aexit__(*exc_info))
    cleanup_error: BaseException | None = None
    done, _ = await asyncio.wait(
        (exit_task,),
        timeout=shutdown_timeout + _STDIN_CLOSE_TIMEOUT,
    )
    if not done:
        try:
            await _terminate_and_reap(process)
        except BaseException as exc:
            cleanup_error = exc
        done, _ = await asyncio.wait((exit_task,), timeout=_MANAGER_SETTLE_TIMEOUT)
    if not done:
        exit_task.cancel()
        done, _ = await asyncio.wait((exit_task,), timeout=_MANAGER_SETTLE_TIMEOUT)
        if not done and cleanup_error is None:
            cleanup_error = RuntimeError("OMP ACP SDK process cleanup did not settle.")
    if done:
        if exit_task.cancelled():
            if cleanup_error is None:
                cleanup_error = RuntimeError("OMP ACP SDK process cleanup was cancelled.")
        else:
            try:
                exit_task.result()
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
    if cleanup_error is not None and process.returncode is None:
        try:
            await _terminate_and_reap(process)
        except BaseException as exc:
            if hasattr(cleanup_error, "add_note"):
                cleanup_error.add_note(
                    f"Process escalation also failed ({type(exc).__name__}); cleanup error preserved."
                )
    return cleanup_error


async def _await_agent_process_exit(
    manager: Any,
    process: asyncio.subprocess.Process,
    exc_info: tuple[type[BaseException] | None, BaseException | None, Any],
    shutdown_timeout: float,
) -> tuple[BaseException | None, bool]:
    async def finish() -> BaseException | None:
        try:
            return await _exit_agent_process_manager(manager, process, exc_info, shutdown_timeout)
        except BaseException as exc:
            return exc

    finish_task = asyncio.create_task(finish())
    owner = asyncio.current_task()
    interrupted = False
    while not finish_task.done():
        try:
            await asyncio.shield(finish_task)
        except asyncio.CancelledError:
            interrupted = True
            if owner is not None:
                owner.uncancel()
        except BaseException:
            break
    return finish_task.result(), interrupted


class _FrameLimitError(ValueError):
    """Payload-free marker for asyncio's incoming JSONL size rejection."""


class _EOFReader(asyncio.StreamReader):
    """Observe terminal stdout reads without a second consumer or SDK patches.

    The SDK requires a StreamReader instance. Delegate only its readline API;
    the SDK remains the sole stdout consumer and keeps its normal frame ordering.
    """

    def __init__(self, source: asyncio.StreamReader) -> None:
        super().__init__()
        self._source = source
        self.failure: Exception | None = None
        self.failure_ready = asyncio.Event()

    async def readline(self) -> bytes:
        try:
            line = await self._source.readline()
            if not line:
                self.failure = ConnectionError("OMP ACP stdout closed.")
                self.failure_ready.set()
            return line
        except Exception as exc:
            # readline wraps LimitOverrunError in ValueError. Replace it before
            # the SDK logs a traceback; never include the rejected frame.
            if isinstance(exc, asyncio.LimitOverrunError) or isinstance(
                exc.__context__, asyncio.LimitOverrunError
            ):
                failure = _FrameLimitError("OMP ACP incoming frame exceeds the stream limit.")
            else:
                failure = _safe_cause(exc)
            self.failure = failure
            self.failure_ready.set()
            raise failure from None


@asynccontextmanager
async def _spawn_agent_connection(
    callbacks: Any, command: str, *args: str,
    transport_kwargs: Mapping[str, Any] | None = None, **kwargs: Any,
) -> AsyncGenerator[Any, None]:
    env = kwargs.pop("env", None)
    cwd = kwargs.pop("cwd", None)
    async with spawn_stdio_transport(
        command, *args, env=env, cwd=cwd, **dict(transport_kwargs or {}),
    ) as (reader, writer, process):
        stdout = _EOFReader(reader)
        connection = connect_to_agent(callbacks, writer, stdout, **kwargs)
        try:
            yield connection, process, stdout
        finally:
            await connection.close()


@asynccontextmanager
async def _bounded_spawn_agent_process(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
    """Keep public SDK transport cleanup while bounding the complete teardown."""
    transport_kwargs = dict(kwargs.get("transport_kwargs") or {})
    shutdown_timeout = float(transport_kwargs.get("shutdown_timeout", _SHUTDOWN_TIMEOUT))
    manager = _spawn_agent_connection(*args, **kwargs)
    connection, process, stdout = await manager.__aenter__()
    process = cast(asyncio.subprocess.Process, process)
    try:
        yield connection, process, stdout
    except BaseException as primary:
        cleanup_error, _ = await _await_agent_process_exit(
            manager, process, (type(primary), primary, primary.__traceback__), shutdown_timeout,
        )
        if cleanup_error is not None and hasattr(primary, "add_note"):
            primary.add_note(
                f"OMP ACP cleanup also failed ({type(cleanup_error).__name__}); original failure preserved."
            )
        raise
    else:
        cleanup_error, interrupted = await _await_agent_process_exit(
            manager, process, (None, None, None), shutdown_timeout,
        )
        if cleanup_error is not None:
            # The session already produced its result; teardown cannot undo it.
            logger.warning("OMP ACP cleanup failed after a completed session (%s).", type(cleanup_error).__name__)
        if interrupted:
            raise asyncio.CancelledError


def validate_stream_limit_bytes(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("omp-acp-provider.settings.stream_limit_bytes must be a positive integer")
    return value


def _resolve_stream_limit_bytes(configured_limit: int) -> int:
    configured_limit = validate_stream_limit_bytes(configured_limit)
    override = os.getenv("HERMES_OMP_ACP_STREAM_LIMIT_BYTES", "").strip()
    if not override:
        return configured_limit
    try:
        limit = int(override)
        if limit <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("HERMES_OMP_ACP_STREAM_LIMIT_BYTES must be a positive integer") from None
    return limit


def _resolve_command() -> str:
    return os.getenv("HERMES_OMP_ACP_COMMAND", "").strip() or "omp"


def _resolve_args() -> list[str]:
    return shlex.split(os.getenv("HERMES_OMP_ACP_ARGS", "").strip()) or ["acp"]


def _resolve_home_dir() -> str:
    """Return a stable HOME for a child ACP process."""
    if home := os.environ.get("HOME", "").strip():
        return home
    if (expanded := os.path.expanduser("~")) and expanded != "~":
        return expanded
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_dir.strip() or tempfile.gettempdir()
    except (ImportError, OSError, AttributeError, KeyError, TypeError):
        return tempfile.gettempdir()


def _build_subprocess_env(*, inherit_credentials: bool) -> dict[str, str]:
    from hermes_constants import apply_subprocess_home_env
    from tools.environments.local import hermes_subprocess_env

    env = hermes_subprocess_env(inherit_credentials=inherit_credentials)
    env["HOME"] = _resolve_home_dir()
    apply_subprocess_home_env(env)
    return env


class _StderrDiagnostics:
    """Bound the entire block; never publish a context-free secret suffix.

    Chunk and newline boundaries are not redaction boundaries. If the whole
    block cannot be retained, discard it permanently while continuing to drain.
    """

    def __init__(self) -> None:
        self._data = bytearray()
        self._overflow = False
        self._finished = False

    @property
    def retained_bytes(self) -> int:
        return len(self._data)

    def feed(self, chunk: bytes) -> None:
        if self._overflow:
            return
        if len(self._data) + len(chunk) > _STDERR_LIMIT_BYTES:
            self._data.clear()
            self._overflow = True
        else:
            self._data.extend(chunk)

    def finish(self) -> None:
        self._finished = True

    def text(self) -> str:
        if self._overflow:
            return "[stderr omitted: diagnostic byte limit exceeded]"
        if not self._finished:
            return "[stderr omitted: incomplete diagnostic block]"
        return _safe_detail(self._data.decode("utf-8", errors="replace")).strip()


async def _drain_stderr(stream: asyncio.StreamReader, tail: _StderrDiagnostics) -> None:
    while chunk := await stream.read(4096):
        tail.feed(chunk)
    tail.finish()


async def _wait_for_stderr(task: asyncio.Task[None] | None, timeout: float = 0.5) -> None:
    if task is None:
        return
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(asyncio.shield(task), timeout=timeout)


def _process_exit_error(
    process: asyncio.subprocess.Process, tail: _StderrDiagnostics,
) -> RuntimeError:
    message = f"OMP ACP process exited early (exit code {process.returncode})"
    stderr_text = tail.text()
    return RuntimeError(f"{message}: {stderr_text}" if stderr_text else message)
