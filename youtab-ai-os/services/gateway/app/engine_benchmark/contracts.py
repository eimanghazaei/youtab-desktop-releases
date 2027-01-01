"""Strict, inert contracts for the WP-07 paired benchmark.

The benchmark stores measurements and opaque fixture fingerprints, never
prompts, responses, endpoints, credentials, or provider error bodies.  This is
both the reproducibility boundary and the OWASP data-minimisation boundary.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchmarkContractError(ValueError):
    """A benchmark record cannot support a trustworthy comparison."""


class Arm(str, Enum):
    DIRECT_NATIVE = "a0_direct_native"
    THIN_ADAPTER = "a1_thin_adapter"
    EP0 = "b_ep0"
    EP1 = "c_ep1"
    AGENT = "d_agent"


class ControlledVariables(BaseModel):
    """Opaque equality keys for every variable that must stay paired."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine_version: str = Field(min_length=1, max_length=128)
    runtime: str = Field(min_length=1, max_length=128)
    quantization: str = Field(min_length=1, max_length=64)
    hardware_region: str = Field(min_length=1, max_length=128)
    system_prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    user_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    context_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tools_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_schema_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache_state: Literal["cold", "warm"]
    scorer_version: str = Field(min_length=1, max_length=64)


class CapabilityObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    required: frozenset[str] = Field(default_factory=frozenset, max_length=64)
    preserved: frozenset[str] = Field(default_factory=frozenset, max_length=64)
    streaming_correct: bool
    structured_output_valid: bool
    tool_calls_succeeded: bool
    context_cache_correct: bool
    cancellation_correct: bool


class InvocationObservation(BaseModel):
    """One measured arm, deliberately excluding sensitive request/response data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fixture_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._:-]{2,127}$")
    task_kind: str = Field(min_length=1, max_length=64)
    arm: Arm
    controls: ControlledVariables
    quality_score: float = Field(ge=0.0, le=1.0)
    task_succeeded: bool
    ttft_ms: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    cost_microunits: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    orchestration_tokens: int = Field(ge=0)
    model_call_count: int = Field(ge=0)
    rag_call_count: int = Field(ge=0)
    full_memory_scan_count: int = Field(ge=0)
    agent_run_count: int = Field(ge=0)
    durable_write_count: int = Field(ge=0)
    human_approval_count: int = Field(ge=0)
    semantic_rewrite_count: int = Field(ge=0)
    false_denial: bool
    capabilities: CapabilityObservation

    @model_validator(mode="after")
    def _success_cannot_contradict_the_observation(self) -> InvocationObservation:
        if self.task_succeeded and self.quality_score == 0:
            raise BenchmarkContractError("successful task cannot have zero quality")
        if not self.capabilities.required.issubset(self.capabilities.preserved):
            raise BenchmarkContractError("required native capability was not preserved")
        return self


class BenchmarkBudget(BaseModel):
    """Pre-registered acceptance limits; never derived after seeing results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quality_noninferiority_margin: float = Field(ge=0.0, le=1.0)
    max_latency_overhead_ratio: float = Field(ge=0.0)
    max_cost_overhead_microunits: int = Field(ge=0)
    confidence_method: Literal["paired_all_cases"] = "paired_all_cases"


class PairVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fixture_id: str
    control_arm: Arm
    candidate_arm: Arm
    passed: bool
    reasons: tuple[str, ...] = ()


class SuiteVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    passed: bool
    pair_verdicts: tuple[PairVerdict, ...]
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    p99_latency_ms: float = Field(ge=0.0)
    total_cost_microunits: int = Field(ge=0)
