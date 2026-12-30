"""Pure baseline regression diffing for BeIR eval-gate runs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from rag_bench.beir_multi import MultiBeirArmSummary

_FLOAT_TOL = 1e-12


class BaselineArmMetrics(BaseModel):
    """Validated reference metrics for one dataset/arm pair."""

    dataset: str
    arm_name: str
    ndcg_at_10: float
    mrr_at_10: float = 0.0


class ArmBaselineDelta(BaseModel):
    """Per-dataset, per-arm metric deltas against a baseline snapshot."""

    dataset: str
    arm_name: str
    current_ndcg10: float
    baseline_ndcg10: float
    delta_ndcg10: float
    current_mrr10: float
    baseline_mrr10: float
    delta_mrr: float
    regressed: bool


class EvalBaselineDiffResult(BaseModel):
    """Result returned by `compare_eval_baseline`."""

    passed: bool
    max_drop_threshold: float
    compared_arms: int
    deltas: list[ArmBaselineDelta] = Field(default_factory=list)
    regressed_arms: list[str] = Field(default_factory=list)
    missing_current_arms: list[str] = Field(default_factory=list)
    new_arms: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


def _require_finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite (NaN/inf rejected), got {value!r}")
    return num


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value.strip()


def _extract_raw_baseline_items(baseline_payload: object) -> list[object]:
    if isinstance(baseline_payload, list):
        return baseline_payload
    if isinstance(baseline_payload, Mapping):
        for key in ("arms", "beir_multi"):
            if key in baseline_payload:
                candidate = baseline_payload[key]
                if not isinstance(candidate, list):
                    raise ValueError(
                        f"baseline_payload[{key!r}] must be a list, got {type(candidate).__name__}"
                    )
                return candidate
    raise ValueError(
        "baseline_payload must be a JSON array of arm objects or an object containing "
        "an 'arms' or 'beir_multi' list."
    )


def parse_baseline_arms(baseline_payload: object) -> dict[tuple[str, str], BaselineArmMetrics]:
    """Validate and index baseline arm records by `(dataset, arm_name)`."""
    raw_items = _extract_raw_baseline_items(baseline_payload)
    indexed: dict[tuple[str, str], BaselineArmMetrics] = {}
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"baseline[{idx}] must be an object, got {type(item).__name__}")
        if "ndcg_at_10" not in item:
            raise ValueError(f"baseline[{idx}] missing required field 'ndcg_at_10'")
        ds = _require_nonempty_str(item.get("dataset"), f"baseline[{idx}].dataset")
        arm = _require_nonempty_str(item.get("arm_name"), f"baseline[{idx}].arm_name")
        ndcg = _require_finite_float(item.get("ndcg_at_10"), f"baseline[{idx}].ndcg_at_10")
        raw_mrr = item.get("mrr_at_10", 0.0)
        mrr = _require_finite_float(raw_mrr, f"baseline[{idx}].mrr_at_10")
        key = (ds, arm)
        if key in indexed:
            raise ValueError(f"Duplicate baseline entry for dataset={ds!r}, arm_name={arm!r}")
        indexed[key] = BaselineArmMetrics(
            dataset=ds,
            arm_name=arm,
            ndcg_at_10=ndcg,
            mrr_at_10=mrr,
        )
    return indexed


def _index_current_arms(
    arms: Sequence[MultiBeirArmSummary],
) -> dict[tuple[str, str], BaselineArmMetrics]:
    indexed: dict[tuple[str, str], BaselineArmMetrics] = {}
    for idx, arm in enumerate(arms):
        ds = _require_nonempty_str(arm.dataset, f"arms[{idx}].dataset")
        name = _require_nonempty_str(arm.arm_name, f"arms[{idx}].arm_name")
        ndcg = _require_finite_float(arm.ndcg_at_10, f"arms[{idx}].ndcg_at_10")
        mrr = _require_finite_float(arm.mrr_at_10, f"arms[{idx}].mrr_at_10")
        key = (ds, name)
        if key in indexed:
            raise ValueError(f"Duplicate current arm entry for dataset={ds!r}, arm_name={name!r}")
        indexed[key] = BaselineArmMetrics(
            dataset=ds,
            arm_name=name,
            ndcg_at_10=ndcg,
            mrr_at_10=mrr,
        )
    return indexed


def _compute_delta(
    cur: BaselineArmMetrics,
    base: BaselineArmMetrics,
    max_drop: float,
) -> ArmBaselineDelta:
    raw_ndcg_delta = cur.ndcg_at_10 - base.ndcg_at_10
    raw_mrr_delta = cur.mrr_at_10 - base.mrr_at_10
    if not math.isfinite(raw_ndcg_delta) or not math.isfinite(raw_mrr_delta):
        raise ValueError(
            f"Non-finite delta computed for {cur.dataset}:{cur.arm_name}"
        )
    regressed = raw_ndcg_delta < -(max_drop + _FLOAT_TOL)
    return ArmBaselineDelta(
        dataset=cur.dataset,
        arm_name=cur.arm_name,
        current_ndcg10=cur.ndcg_at_10,
        baseline_ndcg10=base.ndcg_at_10,
        delta_ndcg10=round(raw_ndcg_delta, 6),
        current_mrr10=cur.mrr_at_10,
        baseline_mrr10=base.mrr_at_10,
        delta_mrr=round(raw_mrr_delta, 6),
        regressed=regressed,
    )


def _format_violation_delta(cur_ndcg: float, base_ndcg: float, max_drop: float) -> str:
    raw_delta = cur_ndcg - base_ndcg
    if f"{raw_delta:+.4f}" != f"{-max_drop:+.4f}":
        return f"delta {raw_delta:+.4f} < -{max_drop:.4f}"
    if f"{raw_delta:+.6f}" != f"{-max_drop:+.6f}":
        return f"delta {raw_delta:+.6f} < -{max_drop:.6f}"
    return f"delta {raw_delta:+.12f} < -{max_drop:.12f}"


def compare_eval_baseline(
    arms: Sequence[MultiBeirArmSummary],
    baseline_payload: Mapping[str, Any] | list[Any],
    max_drop: float = 0.015,
    *,
    strict_missing: bool = False,
) -> EvalBaselineDiffResult:
    """Compare current BeIR arm summaries against a baseline JSON payload."""
    max_drop_val = _require_finite_float(max_drop, "max_drop")
    if max_drop_val < 0.0:
        raise ValueError(f"max_drop must be >= 0.0, got {max_drop_val!r}")
    if max_drop_val == 0.0:
        max_drop_val = 0.0

    base_map = parse_baseline_arms(baseline_payload)
    cur_map = _index_current_arms(arms)

    matched_keys = sorted(set(base_map) & set(cur_map))
    missing_current = [f"{ds}:{name}" for ds, name in sorted(set(base_map) - set(cur_map))]
    new_arms = [f"{ds}:{name}" for ds, name in sorted(set(cur_map) - set(base_map))]

    deltas: list[ArmBaselineDelta] = []
    regressed_arms: list[str] = []
    violations: list[str] = []

    for key in matched_keys:
        delta = _compute_delta(cur_map[key], base_map[key], max_drop_val)
        deltas.append(delta)
        if delta.regressed:
            arm_id = f"{delta.dataset}:{delta.arm_name}"
            regressed_arms.append(arm_id)
            delta_msg = _format_violation_delta(
                delta.current_ndcg10, delta.baseline_ndcg10, max_drop_val
            )
            violations.append(
                f"{delta.dataset}/{delta.arm_name}: nDCG@10 {delta.current_ndcg10:.4f} "
                f"vs baseline {delta.baseline_ndcg10:.4f} ({delta_msg})"
            )

    if not matched_keys:
        violations.append("no matching dataset/arm entries between current run and baseline")
    if strict_missing and missing_current:
        for arm_id in missing_current:
            violations.append(f"missing baseline arm in current run: {arm_id}")

    passed = len(matched_keys) > 0 and len(regressed_arms) == 0 and len(violations) == 0
    return EvalBaselineDiffResult(
        passed=passed,
        max_drop_threshold=max_drop_val,
        compared_arms=len(matched_keys),
        deltas=deltas,
        regressed_arms=regressed_arms,
        missing_current_arms=missing_current,
        new_arms=new_arms,
        violations=violations,
    )


__all__ = [
    "ArmBaselineDelta",
    "BaselineArmMetrics",
    "EvalBaselineDiffResult",
    "compare_eval_baseline",
    "parse_baseline_arms",
]
