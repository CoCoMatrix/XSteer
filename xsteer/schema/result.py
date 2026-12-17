"""One record per evaluated episode (written as JSON lines)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from xsteer.conventions import INTERFACE_VERSION


class Cost(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    wall_s: float = 0.0  # the whole episode: simulation, models, video
    # Model time as the loop sees it (inference plus transport), per system part.
    s1_calls: int = 0
    s1_act_s: float = 0.0
    s1_observe_s: float = 0.0
    s2_calls: int = 0
    s2_plan_s: float = 0.0


class EpisodeResult(BaseModel):
    run_id: str
    suite_version: str
    entry_id: str
    seed: int
    system: dict[str, str]  # e.g. {"s1": "...", "s2": "..."} or {"e2e": "..."}
    # What each part reports about itself, e.g. {"s1": {"policy": "vpp2", "checkpoint": "..."}}.
    models: dict[str, dict[str, str]] = Field(default_factory=dict)
    success: bool
    ever_success: bool | None = None
    first_success_step: int | None = None
    final_success: bool | None = None
    terminal_validation_ticks: int | None = None
    eval_version: str | None = None
    protocol: str | None = None
    history_condition: str | None = None
    source_entry: str | None = None
    branch_step: int | None = None
    branch_witness_sha256: str | None = None
    layout_seed: int | None = None
    progress: float | None = None  # rubric progress in [0, 1]
    attempts: int = Field(default=1, ge=1)  # Iterate track
    success_at_attempt: int | None = None
    command_log_uri: str | None = None
    cost: Cost = Field(default_factory=Cost)
    git_commit: str
    interface_version: str = INTERFACE_VERSION
