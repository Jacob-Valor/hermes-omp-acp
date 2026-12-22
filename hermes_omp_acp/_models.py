"""Model discovery and selection from ACP session state."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(by_alias=True)
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def _enabled_id_list(entries: Any, key: str) -> list[str]:
    """Return ordered, unique model ids, excluding ACP options explicitly disabled by Hermes."""
    seen: set[str] = set()
    result: list[str] = []
    for entry in entries or []:
        if not isinstance(entry, Mapping):
            continue
        value = str(entry.get(key) or "").strip()
        metadata = entry.get("_meta")
        disabled = (
            isinstance(metadata, Mapping)
            and str(metadata.get("copilotEnablement") or "").strip().lower() == "disabled"
        )
        if not value or value in seen or disabled:
            continue
        seen.add(value)
        result.append(value)
    return result


def _model_config_option(session: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return next(
        (
            option
            for option in session.get("configOptions") or []
            if isinstance(option, Mapping)
            and "model" in (option.get("category"), option.get("id"))
        ),
        None,
    )


def _option_model_ids(option: Mapping[str, Any]) -> list[str]:
    """Return selectable ids from a flat or grouped ACP select option."""
    entries: list[Any] = []
    for entry in option.get("options") or []:
        if isinstance(entry, Mapping) and isinstance(entry.get("options"), list):
            entries.extend(entry["options"])
        else:
            entries.append(entry)
    return _enabled_id_list(entries, "value")


def _legacy_session_model_ids(session: Mapping[str, Any]) -> list[str]:
    models = session.get("models") or {}
    return _enabled_id_list(_as_mapping(models).get("availableModels"), "modelId")


def _session_model_ids(session: Mapping[str, Any]) -> list[str]:
    if option := _model_config_option(session):
        return _option_model_ids(option)
    return _legacy_session_model_ids(session)


def _model_selection_request(
    session: Mapping[str, Any], requested_model: str
) -> tuple[str, dict[str, str]] | None:
    session_id = str(session.get("sessionId") or "").strip()
    requested_model = str(requested_model or "").strip()
    if not session_id or not requested_model:
        return None
    if option := _model_config_option(session):
        if requested_model not in _option_model_ids(option):
            return None
        return "session/set_config_option", {
            "sessionId": session_id,
            "configId": str(option.get("id") or "model"),
            "value": requested_model,
        }
    available = _legacy_session_model_ids(session)
    if available and requested_model not in available:
        return None
    return "session/set_model", {"sessionId": session_id, "modelId": requested_model}
