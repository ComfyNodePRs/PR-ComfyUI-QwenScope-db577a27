"""Custom socket types for QwenScope nodes.

Single source of truth so every node imports the same `io.Custom(...)`
identity (the V3 API treats two `Custom("X")` instances as the same
socket type because the underlying string matches).
"""

from __future__ import annotations

try:
    from comfy_api.latest import io
    QSCOPE_MODEL = io.Custom("QSCOPE_MODEL")
    QSCOPE_SAE = io.Custom("QSCOPE_SAE")
    QSCOPE_FEATURES = io.Custom("QSCOPE_FEATURES")
    QSCOPE_STEER = io.Custom("QSCOPE_STEER")
    AVAILABLE = True
except Exception:                                         # pragma: no cover
    QSCOPE_MODEL = QSCOPE_SAE = QSCOPE_FEATURES = QSCOPE_STEER = None
    AVAILABLE = False
