"""Catalog of every Qwen-Scope SAE released on HuggingFace.

Each entry maps a SAE repo to the LLM it was trained from, plus the
metadata we can read straight off the repo name (dictionary width and
top-K sparsity). Hidden size and layer count come from the LLM's config
at load time, not from this table — keeps the registry honest if Qwen
ships new variants.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SAEEntry:
    repo_id: str          # HF repo for the SAE pack
    base_model_id: str    # default HF repo for the underlying LLM
    family: str           # "Qwen3.5" | "Qwen3"
    label: str            # short display name e.g. "Qwen3.5-2B"
    d_sae: int            # dictionary width
    l0: int               # top-K sparsity
    is_moe: bool = False  # A3B variants

    @property
    def display(self) -> str:
        moe = " (MoE)" if self.is_moe else ""
        return f"{self.label}{moe}  ·  W={self.d_sae//1024}K  ·  L0={self.l0}"


SAE_REGISTRY: tuple[SAEEntry, ...] = (
    # ── Qwen3.5 family ────────────────────────────────────────────────
    SAEEntry("Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50",
             "Qwen/Qwen3.5-2B",  "Qwen3.5", "Qwen3.5-2B", 32768, 50),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100",
             "Qwen/Qwen3.5-2B",  "Qwen3.5", "Qwen3.5-2B", 32768, 100),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50",
             "Qwen/Qwen3.5-9B",  "Qwen3.5", "Qwen3.5-9B", 65536, 50),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100",
             "Qwen/Qwen3.5-9B",  "Qwen3.5", "Qwen3.5-9B", 65536, 100),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50",
             "Qwen/Qwen3.5-27B", "Qwen3.5", "Qwen3.5-27B", 81920, 50),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100",
             "Qwen/Qwen3.5-27B", "Qwen3.5", "Qwen3.5-27B", 81920, 100),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W32K-L0_50",
             "Qwen/Qwen3.5-35B-A3B", "Qwen3.5", "Qwen3.5-35B-A3B", 32768, 50, is_moe=True),
    SAEEntry("Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W128K-L0_100",
             "Qwen/Qwen3.5-35B-A3B", "Qwen3.5", "Qwen3.5-35B-A3B", 131072, 100, is_moe=True),
    # ── Qwen3 family ──────────────────────────────────────────────────
    SAEEntry("Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
             "Qwen/Qwen3-1.7B-Base", "Qwen3", "Qwen3-1.7B", 32768, 50),
    SAEEntry("Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100",
             "Qwen/Qwen3-1.7B-Base", "Qwen3", "Qwen3-1.7B", 32768, 100),
    SAEEntry("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50",
             "Qwen/Qwen3-8B-Base", "Qwen3", "Qwen3-8B", 65536, 50),
    SAEEntry("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_100",
             "Qwen/Qwen3-8B-Base", "Qwen3", "Qwen3-8B", 65536, 100),
    SAEEntry("Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50",
             "Qwen/Qwen3-30B-A3B-Base", "Qwen3", "Qwen3-30B-A3B", 32768, 50, is_moe=True),
    SAEEntry("Qwen/SAE-Res-Qwen3-30B-A3B-Base-W128K-L0_100",
             "Qwen/Qwen3-30B-A3B-Base", "Qwen3", "Qwen3-30B-A3B", 131072, 100, is_moe=True),
)

_BY_REPO: dict[str, SAEEntry] = {e.repo_id: e for e in SAE_REGISTRY}
_BY_DISPLAY: dict[str, SAEEntry] = {e.display: e for e in SAE_REGISTRY}


def all_displays() -> list[str]:
    return [e.display for e in SAE_REGISTRY]


def all_repos() -> list[str]:
    return [e.repo_id for e in SAE_REGISTRY]


def by_display(display: str) -> SAEEntry | None:
    return _BY_DISPLAY.get(display)


def by_repo(repo_id: str) -> SAEEntry | None:
    return _BY_REPO.get(repo_id)


def base_models() -> list[str]:
    seen: list[str] = []
    for e in SAE_REGISTRY:
        if e.base_model_id not in seen:
            seen.append(e.base_model_id)
    return seen


# Best-known hidden sizes per base model. Used only for "did you mean…?"
# suggestions when an SAE / encoder dim doesn't match — the SAE weights
# themselves remain the authoritative source.
_KNOWN_D_MODEL: dict[str, int] = {
    "Qwen/Qwen3.5-2B": 2048,
    "Qwen/Qwen3.5-9B": 4096,
    "Qwen/Qwen3.5-27B": 5120,
    "Qwen/Qwen3.5-35B-A3B": 4096,
    "Qwen/Qwen3-1.7B-Base": 2048,
    "Qwen/Qwen3-8B-Base": 4096,
    "Qwen/Qwen3-30B-A3B-Base": 2048,
}


def suggest_for_d_model(d_model: int) -> list[SAEEntry]:
    """Registry entries whose underlying base model has the given hidden size."""
    return [e for e in SAE_REGISTRY
            if _KNOWN_D_MODEL.get(e.base_model_id) == d_model]
