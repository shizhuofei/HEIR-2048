"""Compatibility helpers for older vLLM (e.g. 0.6.x) and mixed TRL installs.

- Filters :class:`~vllm.engine.arg_utils.EngineArgs` kwargs so unknown options (e.g.
  ``enable_sleep_mode`` on newer TRL docs) do not crash older engines.
- Lazy TRL ``VLLMClient`` import: server mode needs it; colocate does not.
- No-op or guarded calls when ``LLM`` lacks ``sleep`` / ``wake_up`` / ``reset_prefix_cache``.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Optional, Type

_ENGINE_ARG_NAMES: frozenset[str] | None = None


def engine_arg_field_names() -> frozenset[str]:
    global _ENGINE_ARG_NAMES
    if _ENGINE_ARG_NAMES is None:
        from vllm.engine.arg_utils import EngineArgs

        _ENGINE_ARG_NAMES = frozenset(f.name for f in dataclasses.fields(EngineArgs))
    return _ENGINE_ARG_NAMES


def filter_engine_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs accepted by the installed vLLM ``EngineArgs``."""
    valid = engine_arg_field_names()
    dropped = [k for k in kwargs if k not in valid]
    if dropped:
        warnings.warn(
            "This vLLM build ignores unsupported EngineArgs: "
            + ", ".join(sorted(dropped))
            + ". Consider upgrading vLLM if you need them.",
            UserWarning,
            stacklevel=2,
        )
    return {k: v for k, v in kwargs.items() if k in valid}


def try_import_trl_vllm_client() -> Optional[Type[Any]]:
    """Return TRL's ``VLLMClient`` or ``None`` if import fails (old vLLM / ABI issues)."""
    try:
        from trl.extras.vllm_client import VLLMClient

        return VLLMClient
    except Exception:
        return None


def try_import_guided_decoding_params() -> Optional[Type[Any]]:
    try:
        from vllm.sampling_params import GuidedDecodingParams

        return GuidedDecodingParams
    except Exception:
        return None


def safe_vllm_sleep(engine: Any, level: int = 2) -> None:
    sleep = getattr(engine, "sleep", None)
    if callable(sleep):
        try:
            sleep(level=level)
        except TypeError:
            sleep()


def safe_vllm_wake_up(engine: Any, tags: list[str] | None = None) -> None:
    wake = getattr(engine, "wake_up", None)
    if not callable(wake):
        return
    try:
        if tags is not None:
            wake(tags=tags)
        else:
            wake()
    except TypeError:
        wake()


def safe_reset_prefix_cache(engine: Any) -> None:
    fn = getattr(engine, "reset_prefix_cache", None)
    if callable(fn):
        fn()


def completion_token_ids(output: Any) -> list[int]:
    """Extract token id list from a vLLM completion output object."""
    if hasattr(output, "token_ids"):
        return list(output.token_ids)
    if hasattr(output, "tokens"):
        return list(output.tokens)
    raise AttributeError(f"Completion output {type(output)!r} has no token_ids/tokens")


def make_guided_decoding_params(regex: str | None) -> Any:
    """Return ``GuidedDecodingParams`` for ``regex``, or ``None`` if unsupported."""
    if not regex:
        return None
    cls = try_import_guided_decoding_params()
    if cls is None:
        warnings.warn(
            "Guided decoding (regex) was set but GuidedDecodingParams could not be loaded; ignoring.",
            UserWarning,
            stacklevel=2,
        )
        return None
    try:
        return cls(backend="outlines", regex=regex)
    except Exception as exc:
        warnings.warn(
            f"Could not build GuidedDecodingParams ({exc!r}); guided decoding disabled.",
            UserWarning,
            stacklevel=2,
        )
        return None


def build_sampling_params(SamplingParams: Type[Any], **kwargs: Any) -> Any:
    """Build ``SamplingParams``, dropping unsupported fields for older vLLM."""
    # Drop Nones (msgspec may not like them)
    clean = {k: v for k, v in kwargs.items() if v is not None}
    try:
        return SamplingParams(**clean)
    except TypeError:
        pass
    # Progressive stripping for legacy builds
    for drop in ("guided_decoding", "min_p", "presence_penalty", "repetition_penalty"):
        if drop in clean:
            warnings.warn(
                f"This vLLM build does not accept SamplingParams.{drop}; retrying without it.",
                UserWarning,
                stacklevel=2,
            )
            clean = {k: v for k, v in clean.items() if k != drop}
            try:
                return SamplingParams(**clean)
            except TypeError:
                continue
    return SamplingParams(**clean)
