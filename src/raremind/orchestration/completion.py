"""Lightweight endpoint validation used before loading RareMind models."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional


CURRENT_STAGE9_PROMPT_VERSION = "stage9_group_only_v4_final_fusion"
CURRENT_CASE_SIGNAL_VERSION = "raremind-case-signal-v4.0-guideline-grounded-triage"
STAGE10_REQUIRED_COLUMNS = {
    "case_id", "status", "output_type", "action_rank", "action",
    "departments", "explanation",
}


def _load_json_object(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        with path.open(encoding="utf-8-sig") as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def valid_json_object(path: str | Path) -> bool:
    return _load_json_object(Path(path)) is not None


def valid_case_signal(path: str | Path) -> bool:
    value = _load_json_object(Path(path))
    method = (value or {}).get("method", {}) or {}
    return bool(
        value
        and method.get("version") == CURRENT_CASE_SIGNAL_VERSION
        and value.get("case_signal_class") in {
            "genetic_signal_present", "control_or_acquired_signal_present",
            "insufficient_information",
        }
        and value.get("diagnostic_rankability") in {
            "rankable", "not_rankable", "indeterminate",
        }
    )


def valid_tsv(
    path: str | Path,
    *,
    required_columns: set[str] | None = None,
) -> bool:
    """Validate a TSV by reading only its header and first data row."""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            columns = set(reader.fieldnames or [])
            if not set(required_columns or ()).issubset(columns):
                return False
            return next(reader, None) is not None
    except (OSError, UnicodeError, csv.Error):
        return False


def valid_stage9_report(path: str | Path) -> bool:
    value = _load_json_object(Path(path))
    if value is None:
        return False
    cards = value.get("top_candidates")
    metadata = value.get("synthesis_metadata", {}) or {}
    reconciled = value.get("reconciled", {}) or {}
    return bool(
        str(value.get("synthesis_report", "")).strip()
        and isinstance(cards, list)
        and cards
        and metadata.get("prompt_version") == CURRENT_STAGE9_PROMPT_VERSION
        and value.get("report_level") == "group"
        and reconciled.get("method") == "stage8_final_fusion_group_collapse"
    )


def valid_stage10_table(
    path: str | Path,
    *,
    case_id: str,
    next_steps_enabled: bool,
) -> bool:
    """Validate the concise Stage 10 schema without loading the full table."""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not STAGE10_REQUIRED_COLUMNS.issubset(set(reader.fieldnames or [])):
                return False
            first = next(reader, None)
    except (OSError, UnicodeError, csv.Error):
        return False
    if first is None or str(first.get("case_id", "")) != str(case_id):
        return False
    expected_status = "complete" if next_steps_enabled else "disabled"
    return str(first.get("status", "")).strip().lower() == expected_status


def case_complete_for_workflow(
    output_dir: str | Path,
    *,
    case_id: str,
    workflow: str,
    control: bool = False,
    next_steps_enabled: bool = True,
    case_signal_gating: Dict[str, Any] | None = None,
) -> bool:
    """Return whether the requested workflow endpoint is already complete."""
    folder = Path(output_dir)
    if control:
        return valid_json_object(folder / "control_run_summary.json")
    if workflow == "extract":
        return valid_json_object(folder / "stage2_patient_evidence.json")
    terminal = _load_json_object(folder / "terminal_no_diagnostic_signal.json")
    case_signal_terminal = _load_json_object(folder / "terminal_case_signal_gate.json")
    gate_cfg = case_signal_gating or {}
    saved_gate = (case_signal_terminal or {}).get("case_signal_gate", {}) or {}
    gate_config_matches = bool(
        gate_cfg.get("enabled", False)
        and sorted(gate_cfg.get("stop_classes", [
            "control_or_acquired_signal_present", "insufficient_information",
        ])) == sorted(saved_gate.get("stop_classes", []))
        and bool(gate_cfg.get("stop_on_review_required", False))
        == bool(saved_gate.get("stop_on_review_required", False))
    )
    if (
        case_signal_terminal
        and case_signal_terminal.get("status") == "terminal_case_signal_gate"
        and gate_config_matches
    ):
        if workflow == "case-signal":
            return valid_case_signal(folder / "stage3_5_case_signal.json")
        return workflow in {"rank-original", "rank-final", "all"}
    if terminal and terminal.get("status") == "terminal_no_diagnostic_signal":
        # Ordinary diagnostic workflows are complete at the hard Stage-3
        # stop.  An explicitly requested Stage-3.5 screening workflow remains
        # independent and must have its own saved assessment.
        if workflow == "case-signal":
            return valid_case_signal(folder / "stage3_5_case_signal.json")
        return workflow in {"rank-original", "rank-final", "all"}
    if workflow in {"rank-original", "case-signal"}:
        return all((
            valid_tsv(
                folder / "stage3_composite_ranking.tsv",
                required_columns={"disease_id", "disease_name", "total_score"},
            ),
            valid_tsv(
                folder / "stage3_group_ranking.tsv",
                required_columns={"disease_id", "disease_name"},
            ),
            valid_case_signal(folder / "stage3_5_case_signal.json"),
        ))
    if workflow == "rank-final":
        return all((
            valid_tsv(
                folder / "stage8_final_fusion.tsv",
                required_columns={"disease_id", "disease_name", "final_rank"},
            ),
            valid_tsv(
                folder / "stage8_final_group_ranking.tsv",
                required_columns={"disease_id", "disease_name"},
            ),
            valid_json_object(folder / "stage8_reconciled.json"),
        ))
    if workflow == "all":
        return (
            valid_stage9_report(folder / "stage9_reasoning_report.json")
            and valid_stage10_table(
                folder / "stage10_next_steps.tsv",
                case_id=case_id,
                next_steps_enabled=next_steps_enabled,
            )
        )
    raise ValueError(f"Unknown workflow: {workflow!r}")
