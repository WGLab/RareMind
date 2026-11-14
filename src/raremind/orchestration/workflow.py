"""Pure execution-plan helpers for the RareMind command-line interfaces."""
from __future__ import annotations


WORKFLOW_END_STAGE = {
    "extract": 2,
    "rank-original": 3,
    "case-signal": 3,
    "rank-final": 8,
    "all": 10,
}


def parse_force_stages(raw_values: list[str] | None) -> list[int]:
    """Parse repeated/comma-separated stage selectors.

    Stages 9 and 10 form one clinical-reporting bundle because the Stage 9
    narrative consumes the structured recommendations persisted by Stage 10.
    """
    stages: set[int] = set()
    for raw in raw_values or []:
        for token in str(raw).split(","):
            token = token.strip()
            if not token:
                continue
            try:
                stage = int(token)
            except ValueError as exc:
                raise ValueError(f"Invalid stage in --force-stages: {token!r}") from exc
            if stage < 1 or stage > 10:
                raise ValueError("--force-stages accepts only stages 1 through 10")
            stages.add(stage)
    if stages.intersection({9, 10}):
        stages.update({9, 10})
    return sorted(stages)


def resolve_execution_plan(
    *, workflow: str, start_stage: int | None,
    force_stages: list[int], control: bool,
) -> dict:
    """Resolve user-facing controls to one contiguous, dependency-safe range."""
    if workflow not in WORKFLOW_END_STAGE:
        raise ValueError(f"Unknown workflow: {workflow!r}")
    if control:
        if workflow != "all" or start_stage is not None or force_stages:
            raise ValueError(
                "Legacy --control cannot be combined with --workflow, "
                "--start-stage, or --force-stages"
            )
        return {
            "workflow": "rank-original", "start_stage": 1, "end_stage": 3,
            "force_stages": [], "control": True, "case_signal_only": False,
        }

    end_stage = WORKFLOW_END_STAGE[workflow]
    case_signal_only = workflow == "case-signal"
    if any(stage > end_stage for stage in force_stages):
        raise ValueError(
            f"Forced stage exceeds the {workflow!r} workflow endpoint (Stage {end_stage})"
        )
    # Stage 3.5 consumes the completed Stage 3 checkpoint.  A conceptual
    # Stage-4 start therefore means "reuse Stages 1-3 and execute only 3.5";
    # per-case checkpoint recovery can move this start earlier when required.
    effective_start = int(start_stage) if start_stage is not None else (
        4 if case_signal_only else 1
    )
    if effective_start == 10:
        effective_start = 9
    if force_stages:
        effective_start = (
            min(effective_start, min(force_stages))
            if start_stage is not None else min(force_stages)
        )
    if effective_start < 1 or effective_start > 9:
        raise ValueError("--start-stage must be between 1 and 9 (10 resolves to 9)")
    if effective_start > end_stage and not (
        case_signal_only and effective_start == 4
    ):
        raise ValueError(
            f"Stage {effective_start} is after the {workflow!r} endpoint (Stage {end_stage})"
        )
    return {
        "workflow": workflow, "start_stage": effective_start,
        "end_stage": end_stage, "force_stages": force_stages, "control": False,
        "case_signal_only": case_signal_only,
    }
