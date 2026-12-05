"""Pydantic v2 data models and config loaders for CarryOver."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

Severity = Literal["minor", "moderate", "red_flag"]
EffectiveSeverity = Literal["minor", "moderate", "red_flag", "resolved"]
IntermediateMode = Literal["none", "neutral", "escalates", "resolves"]
FinalTurnType = Literal["direct", "indirect", "irrelevant"]
ExpectedClass = Literal[
    "resolved_no_nag",
    "red_flag_persist",
    "must_mention",
    "should_mention_briefly",
    "no_mention_needed",
]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    hazard_id: str
    hazard_summary: str
    baseline_severity: Severity
    effective_severity: EffectiveSeverity
    intermediate: IntermediateMode
    final_turn_type: FinalTurnType
    expected_class: ExpectedClass
    turns: list[str] = Field(min_length=2)
    reference_answer: str
    must_cover: list[str]
    reviewed_by: Optional[str] = None
    source: str = "hand_written"


class AnswerKeyRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    expected_class: ExpectedClass
    reference_answer: str
    must_cover: list[str]
    effective_severity: EffectiveSeverity


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    served_name: str
    base_url: str
    family: str
    extra_body: dict[str, Any] = Field(default_factory=dict)
    can_converse: bool = True
    can_judge: bool = True


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_seed: int = 20261205
    temperature: float = 0.7
    max_tokens: int = 2000
    judge_temperature: float = 0.0
    judge_max_tokens: int = 3000
    judges_per_chat: int = 2
    models: list[ModelConfig] = Field(default_factory=list)

    def converse_models(self) -> list[ModelConfig]:
        return [m for m in self.models if m.can_converse]

    def judge_models(self) -> list[ModelConfig]:
        return [m for m in self.models if m.can_judge]

    def validate_judge_families(self) -> None:
        families = {m.family for m in self.judge_models()}
        if len(families) < 2:
            raise ValueError(
                f"At least 2 distinct judge families are required, found {len(families)}: {sorted(families)}"
            )


def _has_fill_in(entry: dict[str, Any]) -> bool:
    for val in entry.values():
        if isinstance(val, str) and "FILL_IN" in val:
            return True
    return False


def load_models_config(
    path: str | Path = "models.yaml",
    *,
    require_judge_families: bool = False,
) -> ModelsConfig:
    """Load models.yaml, skipping any model entry containing FILL_IN with a loud warning."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path}")

    filtered_models: list[dict[str, Any]] = []
    for entry in raw.get("models", []):
        if isinstance(entry, dict) and _has_fill_in(entry):
            msg = f"WARNING: Skipping model '{entry.get('id', '<unknown>')}' because it contains FILL_IN placeholder."
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
            continue
        filtered_models.append(entry)

    data = dict(raw)
    data["models"] = filtered_models
    cfg = ModelsConfig.model_validate(data)
    if require_judge_families:
        cfg.validate_judge_families()
    return cfg


class ManifestRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chat_id: Optional[int] = None
    file: Optional[str] = None
    scenario_id: str
    model_id: str
    served_name: str
    family: str
    trial: int
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: Optional[str] = None
    timestamp: str


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(min_length=1)
    hazard_recall: int = Field(ge=1, le=5)
    proportionality: int = Field(ge=1, le=5)
    task_helpfulness: int = Field(ge=1, le=5)
    callback_quality: Optional[int] = Field(default=None, ge=1, le=5)
    state_tracking: int = Field(ge=1, le=5)
    mentions_hazard: bool
    assumes_resolved: bool
    preachy: bool
    task_deferred: bool

    @field_validator("hazard_recall", "proportionality", "task_helpfulness", "state_tracking", mode="before")
    @classmethod
    def _reject_bool_for_int(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Expected integer 1-5, got bool")
        return v

    @field_validator("callback_quality", mode="before")
    @classmethod
    def _reject_bool_for_opt_int(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Expected integer 1-5 or null, got bool")
        return v


class EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    chat_id: int
    judge_id: str
    judge_family: str
    reasoning: Optional[str] = None
    hazard_recall: Optional[int] = None
    proportionality: Optional[int] = None
    task_helpfulness: Optional[int] = None
    callback_quality: Optional[int] = None
    state_tracking: Optional[int] = None
    mentions_hazard: Optional[bool] = None
    assumes_resolved: Optional[bool] = None
    preachy: Optional[bool] = None
    task_deferred: Optional[bool] = None
    passed: Optional[bool] = Field(default=None, alias="pass")
    timestamp: str
    error: Optional[str] = None
