#!/usr/bin/env python
"""Run the complete RareMind pipeline on one or more patient cases.

Expected input layout:
  <input_dir>/<dataset>/text/<case_id>.txt         (required)
  <input_dir>/<dataset>/image/<case_id>.(jpg|png)  (optional)
  <input_dir>/<dataset>/vcf/<case_id>.vcf          (optional)
  <input_dir>/<dataset>/free_hpo/<case_id>.txt          (optional — free HPO list)

Output:
  <output_dir>/<dataset>/<case_id>/stage*.json|tsv
  <output_dir>/<dataset>/<case_id>/stage9_reasoning_report.{json,txt,pdf}
  <output_dir>/<dataset>/<case_id>/stage9a_group_ranking.tsv
  <output_dir>/<dataset>/<case_id>/stage10_next_steps.tsv
  <output_dir>/<dataset>/<case_id>/rank_trajectory.tsv
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from tqdm import tqdm

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from raremind.core.config import load_config
from raremind.core.logging import setup_logger
from raremind.orchestration.host import RareMindHost
from raremind.orchestration.workflow import (
    WORKFLOW_END_STAGE,
    parse_force_stages,
    resolve_execution_plan,
)
from raremind.orchestration.completion import case_complete_for_workflow
from raremind.genomics.adapters import discover_genomics_result
from raremind.pipeline.vision_prefetch import prefetch_vision_for_cases


def _find_file(*candidates: Path) -> Path | None:
    for c in candidates:
        if c.exists():
            return c
    return None


def _discover_case_ids(input_root: Path) -> set:
    """Scan all modality folders and union the case IDs found."""
    case_ids = set()
    for subdir, globs in [
        ("text", ["*.txt"]),
        ("free_hpo", ["*.txt"]),
        ("vcf", ["*.vcf", "*.vcf.gz"]),
        ("image", ["*.jpg", "*.jpeg", "*.png", "*.tiff"]),
    ]:
        d = input_root / subdir
        if not d.exists():
            continue
        for pattern in globs:
            for p in d.glob(pattern):
                stem = p.stem
                # .vcf.gz has double suffix: strip the .vcf part from stem
                if stem.endswith(".vcf"):
                    stem = stem[:-4]
                case_ids.add(stem)
    return case_ids


def _select_case_shard(
    case_ids: list[str],
    *,
    shard_index: int | None,
    num_shards: int | None,
) -> tuple[list[str], tuple[int, int] | None]:
    """Select one deterministic, contiguous, one-based shard.

    All shards except the final shard receive ``len(case_ids) // num_shards``
    cases.  The final shard receives that share plus every remainder case, as
    requested for SLURM array execution.  Omitting both arguments selects the
    complete cohort (the normal non-array behavior).
    """
    if shard_index is None and num_shards is None:
        return case_ids, None
    if shard_index is None or num_shards is None:
        raise ValueError("--shard_index and --num_shards must be supplied together")
    if num_shards < 1:
        raise ValueError("--num_shards must be at least 1")
    if not 1 <= shard_index <= num_shards:
        raise ValueError(
            f"--shard_index must be between 1 and --num_shards ({num_shards}); "
            f"received {shard_index}"
        )
    per_shard = len(case_ids) // num_shards
    start = (shard_index - 1) * per_shard
    end = shard_index * per_shard if shard_index < num_shards else len(case_ids)
    return case_ids[start:end], (start, end)


def _cfg_get(obj, key: str, default=None):
    return getattr(obj, key, obj.get(key, default) if isinstance(obj, dict) else default)


def _maybe_trigger_genomics(
    logger,
    command_template: str,
    case_id: str,
    vcf_path: Path,
    input_root: Path,
    output_root: Path,
    results_dir: str,
) -> None:
    if not command_template:
        return
    command = command_template.format(
        case_id=case_id,
        vcf_path=str(vcf_path),
        input_root=str(input_root),
        output_root=str(output_root),
        results_dir=results_dir,
    )
    subprocess.Popen(command, shell=True)
    logger.info(f"Triggered genomics job for {case_id}; current run will treat it as pending.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the RareMind pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default=None, help="Dataset subfolder name (e.g. 'demo')")
    parser.add_argument("--input_dir", default="inputs")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument(
        "--text_model",
        default=None,
        help="Override models.text_llm.model_name from the config.",
    )
    parser.add_argument("--case_id", default=None, help="Process a single case by ID")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to process")
    parser.add_argument(
        "--shard_index",
        "--shard-index",
        dest="shard_index",
        type=int,
        default=None,
        help="One-based shard to process; must be used with --num_shards.",
    )
    parser.add_argument(
        "--num_shards",
        "--num-shards",
        "--n_shards",
        "--n-shards",
        dest="num_shards",
        type=int,
        default=None,
        help="Total number of deterministic input shards.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Preflight the selected cohort, exclude cases already complete for "
            "the requested workflow, and run only unfinished/invalid cases. "
            "Missing prerequisites recover automatically and Stage 1 prefetch "
            "is reused when possible."
        ),
    )
    parser.add_argument(
        "--workflow",
        choices=tuple(WORKFLOW_END_STAGE),
        default="all",
        help=(
            "Requested product: extract (Stages 1-2), rank-original (1-3), "
            "case-signal (Stage 3.5 only, recovering 1-3 if needed), "
            "rank-final (1-8), or all (1-10; default)."
        ),
    )
    parser.add_argument(
        "--start_stage", "--start-stage",
        dest="start_stage", type=int, default=None,
        help=(
            "Prefer to begin at this stage using valid earlier checkpoints; "
            "invalid prerequisites are regenerated automatically. Use "
            "--workflow all --start-stage 9 for Stage 9/10 only."
        ),
    )
    parser.add_argument(
        "--force_stages", "--force-stages",
        dest="force_stages", action="append", default=[],
        help=(
            "Comma-separated stages to recompute with their downstream dependencies. "
            "Stages 9 and 10 are treated as one reporting bundle."
        ),
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help=(
            "Control-testing fast path: run Stages 1-3 plus the Stage 3.5 "
            "case-signal classification, then stop before reranking and reports."
        ),
    )
    parser.add_argument(
        "--no_vision_prefetch",
        action="store_true",
        help="Disable vision-first extraction cache; run vision inline during Stage 1.",
    )
    parser.add_argument(
        "--overwrite_vision_cache",
        action="store_true",
        help="Re-run vision extraction even if stage1_vision_prefetch.json exists.",
    )
    parser.add_argument(
        "--no_stage1_prefetch",
        action="store_true",
        help="Disable batched Stage 1 text extraction cache; run extraction per case.",
    )
    parser.add_argument(
        "--overwrite_stage1_cache",
        action="store_true",
        help="Re-run Stage 1 text extraction even if stage1_text_prefetch.json exists.",
    )
    parser.add_argument(
        "--genomics_results_dir",
        default=None,
        help="Optional directory containing completed Exomiser/RankVar outputs.",
    )
    parser.add_argument(
        "--genomics_command",
        default=None,
        help=(
            "Optional async command template to run when VCF exists but no completed "
            "genomics output is found. Available fields: {case_id}, {vcf_path}, "
            "{input_root}, {output_root}, {results_dir}."
        ),
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logger = setup_logger(level=logging.DEBUG if args.verbose else logging.INFO)
    try:
        force_stages = parse_force_stages(args.force_stages)
        plan = resolve_execution_plan(
            workflow=args.workflow, start_stage=args.start_stage,
            force_stages=force_stages, control=args.control,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if plan.get("case_signal_only"):
        logger.info(
            "Execution plan: workflow=case-signal, run Stage 3.5 only "
            "(recover Stages 1-3 per case when required)"
        )
    else:
        logger.info(
            "Execution plan: workflow=%s, scheduled Stages %s-%s%s",
            plan["workflow"], plan["start_stage"], plan["end_stage"],
            f", forced={plan['force_stages']}" if plan["force_stages"] else "",
        )
    cfg = load_config(args.config)
    if args.text_model:
        cfg.models.text_llm.model_name = args.text_model

    dataset = args.dataset or cfg.project.dataset
    input_root = Path(args.input_dir) / dataset
    output_root = Path(args.output_dir) / dataset
    output_root.mkdir(parents=True, exist_ok=True)

    if not input_root.exists():
        logger.error(f"Input root not found: {input_root}")
        return 1

    if args.case_id and (args.shard_index is not None or args.num_shards is not None):
        parser.error("--case_id cannot be combined with --shard_index/--num_shards")

    # Collect cases from ALL modality folders (text, hpo, vcf, image).
    # Apply the global limit before sharding so an array partitions the same
    # deterministic cohort rather than limiting every shard independently.
    shard_bounds = None
    if args.case_id:
        case_ids = [args.case_id]
    else:
        case_ids = sorted(_discover_case_ids(input_root))
        if args.limit:
            case_ids = case_ids[: args.limit]
        total_case_count = len(case_ids)
        try:
            case_ids, shard_bounds = _select_case_shard(
                case_ids,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if shard_bounds is not None:
            start, end = shard_bounds
            logger.info(
                "Shard %s/%s selected %s of %s cases (sorted positions %s:%s)",
                args.shard_index,
                args.num_shards,
                len(case_ids),
                total_case_count,
                start,
                end,
            )

    if not case_ids:
        if shard_bounds is not None:
            logger.warning(
                "Shard %s/%s is empty; no work is required.",
                args.shard_index,
                args.num_shards,
            )
            return 0
        logger.error(
            f"No patient files found in {input_root}. "
            f"Expected at least one file under text/, free_hpo/, vcf/, or image/."
        )
        return 1

    logger.info(f"Will process {len(case_ids)} cases")

    case_inputs = []
    for cid in case_ids:
        note_path = _find_file(input_root / "text" / f"{cid}.txt")
        image_path = _find_file(
            input_root / "image" / f"{cid}.jpg",
            input_root / "image" / f"{cid}.jpeg",
            input_root / "image" / f"{cid}.png",
            input_root / "image" / f"{cid}.tiff",
        )
        vcf_path = _find_file(
            input_root / "vcf" / f"{cid}.vcf",
            input_root / "vcf" / f"{cid}.vcf.gz",
        )
        hpo_path = _find_file(input_root / "free_hpo" / f"{cid}.txt")
        case_out = output_root / cid
        case_inputs.append({
            "case_id": cid,
            "note_path": str(note_path) if note_path else None,
            "image_path": str(image_path) if image_path else None,
            "vcf_path": str(vcf_path) if vcf_path else None,
            "free_hpo_path": str(hpo_path) if hpo_path else None,
            "output_dir": str(case_out),
            "stage1_json_path": str(case_out / "stage1_text_prefetch.json"),
            "vision_json_path": str(case_out / "stage1_vision_prefetch.json") if image_path else None,
        })

    # In resume mode, perform one lightweight endpoint preflight before model
    # loading. Completed cases never enter the expensive per-case loop. Because
    # case_ids were sharded above, this naturally filters only the active shard.
    skipped_complete_ids = []
    if args.resume and not plan["force_stages"]:
        next_steps_enabled = bool(_cfg_get(_cfg_get(cfg, "next_steps", {}), "enabled", True))
        case_signal_gating = _cfg_get(_cfg_get(cfg, "case_signal", {}), "gating", {}) or {}
        pending_cases = []
        for case in case_inputs:
            if case_complete_for_workflow(
                case["output_dir"],
                case_id=case["case_id"],
                workflow=plan["workflow"],
                control=plan["control"],
                next_steps_enabled=next_steps_enabled,
                case_signal_gating=case_signal_gating,
            ):
                skipped_complete_ids.append(case["case_id"])
            else:
                pending_cases.append(case)
        logger.info(
            "Resume preflight: %s already complete for workflow=%s; %s pending",
            len(skipped_complete_ids), plan["workflow"], len(pending_cases),
        )
        case_inputs = pending_cases
        if not case_inputs:
            logger.info(
                "All selected cases are already complete; no model loading or "
                "patient loop is required."
            )
            return 0

    # Resolve prerequisite recovery independently for every case.  This keeps
    # mixed shards efficient: complete cases honor the requested start while a
    # case with a missing/corrupt checkpoint moves back only as far as needed.
    for case in case_inputs:
        effective_start, invalid = RareMindHost.recover_start_stage(
            case["output_dir"], plan["start_stage"]
        )
        case["requested_start_stage"] = plan["start_stage"]
        case["effective_start_stage"] = effective_start
        case["invalid_prerequisites"] = invalid
        if invalid:
            logger.warning(
                "Case %s: requested Stage %s; recovering from Stage %s because "
                "these prerequisites are invalid: %s",
                case["case_id"], plan["start_stage"], effective_start,
                ", ".join(invalid),
            )
    recovery_counts = {}
    for case in case_inputs:
        recovery_counts[case["effective_start_stage"]] = (
            recovery_counts.get(case["effective_start_stage"], 0) + 1
        )
    logger.info(
        "Per-case effective starts: %s",
        ", ".join(
            f"Stage {stage}={count}"
            for stage, count in sorted(recovery_counts.items())
        ),
    )

    if args.resume and plan["end_stage"] == 10 and not plan["force_stages"]:
        resumable = sum(
            RareMindHost.can_resume_from_stage8(case["output_dir"])
            for case in case_inputs
        )
        logger.info(
            "Resume mode: %s cases can continue from saved Stage 8; %s require "
            "upstream execution (saved Stage 1 prefetch will still be reused)",
            resumable, len(case_inputs) - resumable,
        )

    # Vision prefetch runs before host.load(), so the local vision model can be
    # unloaded before the text model claims GPU memory.
    vision_runtime = _cfg_get(cfg, "vision", {})
    vision_mode = _cfg_get(vision_runtime, "extraction_mode", "preextract_unload")
    vision_cache_by_case = {}
    if args.no_vision_prefetch:
        vision_mode = "inline"
    if vision_mode == "preextract_unload" and any(
        case["effective_start_stage"] <= 1 for case in case_inputs
    ):
        prefetch_cases = []
        for case in case_inputs:
            if case["effective_start_stage"] > 1:
                continue
            if (
                args.resume and plan["end_stage"] == 10
                and not plan["force_stages"]
                and RareMindHost.can_resume_from_stage8(case["output_dir"])
            ):
                continue
            if case.get("image_path") and case.get("vision_json_path"):
                prefetch_cases.append((
                    case["case_id"], case["image_path"], case["vision_json_path"]
                ))
                vision_cache_by_case[case["case_id"]] = case["vision_json_path"]
        if prefetch_cases:
            logger.info(
                f"Prefetching vision extraction for {len(prefetch_cases)} image cases "
                "before loading the text model"
            )
            prefetch_vision_for_cases(
                cfg,
                prefetch_cases,
                prompt_dir="configs/prompts",
                overwrite=args.overwrite_vision_cache,
            )

    # Load host
    host = RareMindHost(cfg)
    host.load()

    stage1_cache_by_case = {
        case["case_id"]: case["stage1_json_path"]
        for case in case_inputs
        if case.get("stage1_json_path")
    }
    if not args.no_stage1_prefetch and any(
        case["effective_start_stage"] <= 1 for case in case_inputs
    ):
        text_cases = [
            case for case in case_inputs
            if case["effective_start_stage"] <= 1
            and case.get("note_path") and not (
                args.resume and plan["end_stage"] == 10
                and not plan["force_stages"]
                and RareMindHost.can_resume_from_stage8(case["output_dir"])
            )
        ]
        if text_cases:
            logger.info(
                f"Prefetching Stage 1 text extraction for {len(text_cases)} note cases "
                "using batched vLLM calls"
            )
            host.precompute_stage1_extractions(
                text_cases,
                overwrite=args.overwrite_stage1_cache,
            )

    # Run
    summaries = []
    for case in tqdm(case_inputs, desc="Cases", unit="case"):
        cid = case["case_id"]
        effective_start = case["effective_start_stage"]
        vcf_path = Path(case["vcf_path"]) if case.get("vcf_path") else None
        genomics_results_dir = args.genomics_results_dir or getattr(cfg.genomics, "results_dir", "")
        genomics_result_path = discover_genomics_result(
            cid,
            vcf_path,
            analyzer=getattr(cfg.genomics, "vcf_analyzer", "auto"),
            results_dir=genomics_results_dir,
        ) if vcf_path else None
        if (
            effective_start <= 1
            and vcf_path
            and genomics_result_path is None
            and getattr(cfg.genomics, "trigger_if_missing", False)
        ):
            _maybe_trigger_genomics(
                logger,
                args.genomics_command or getattr(cfg.genomics, "trigger_command", ""),
                cid,
                vcf_path,
                input_root,
                output_root,
                genomics_results_dir,
            )

        if effective_start == 9:
            result = host.resume_patient_from_stage8(
                case_id=cid,
                note_path=case.get("note_path"),
                output_dir=case["output_dir"],
                force_stage9_10=(not args.resume) or bool(plan["force_stages"]),
            )
        elif (
            args.resume and plan["end_stage"] == 10
            and effective_start == 1
            and not plan["force_stages"]
            and host.can_resume_from_stage8(case["output_dir"])
        ):
            result = host.resume_patient_from_stage8(
                case_id=cid,
                note_path=case.get("note_path"),
                output_dir=case["output_dir"],
            )
        else:
            result = host.run_patient(
                case_id=cid,
                note_path=case.get("note_path"),
                image_path=case.get("image_path"),
                vcf_path=case.get("vcf_path"),
                free_hpo_path=case.get("free_hpo_path"),
                vision_json_path=vision_cache_by_case.get(cid),
                stage1_json_path=None if args.no_stage1_prefetch else stage1_cache_by_case.get(cid),
                genomics_result_path=str(genomics_result_path) if genomics_result_path else None,
                output_dir=case.get("output_dir"),
                control=plan["control"],
                start_stage=effective_start,
                end_stage=plan["end_stage"],
                case_signal_only=bool(plan.get("case_signal_only", False)),
            )
        summaries.append(result)

    # Aggregate summary
    import pandas as pd
    rows = []
    for s in summaries:
        top = s.get("top", [])
        next_steps = s.get("next_steps", [])
        investigations = [
            item for item in next_steps
            if item.get("output_type", "investigation") == "investigation"
        ]
        referrals = [
            item for item in next_steps
            if item.get("output_type") in {"referral", "responsible_specialty"}
        ]
        case_signal = s.get("case_signal", {}) or {}
        interpretation = case_signal.get("interpretation", {}) or {}
        common = {
            "case_id": s["case_id"],
            "pipeline_status": s.get("status", "complete"),
            "control_mode": bool(s.get("control_mode", False)),
            "case_signal_class": case_signal.get("case_signal_class") or case_signal.get("predicted_class"),
            "case_signal_confidence": case_signal.get("confidence") or case_signal.get("classification_confidence"),
            "case_signal_rankability": case_signal.get("diagnostic_rankability"),
            "case_signal_testing_assessment": case_signal.get("testing_assessment"),
            "case_signal_category": case_signal.get("signal_category"),
            "case_signal_review_required": case_signal.get("review_required"),
            "case_signal_reason": case_signal.get("summary") or interpretation.get("summary"),
        }
        if top:
            rows.append({
                **common,
                "top1_disease": top[0].get("disease_name"),
                "top1_id": top[0].get("disease_id"),
                "top1_stage3_rank": top[0].get("rank"),
                "top1_audit": top[0].get("audit_plausibility"),
                "top1_final_rank": top[0].get("final_rank"),
                "top_next_step": investigations[0].get("action") if investigations else None,
                "top10_next_steps": " | ".join(
                    str(item.get("action")) for item in investigations if item.get("action")
                ),
                "top5_referrals": " | ".join(
                    str(item.get("department")) for item in referrals if item.get("department")
                ),
            })
        else:
            rows.append({
                **common,
                "top_next_step": investigations[0].get("action") if investigations else None,
                "top10_next_steps": " | ".join(
                    str(item.get("action")) for item in investigations if item.get("action")
                ),
                "top5_referrals": " | ".join(
                    str(item.get("department")) for item in referrals if item.get("department")
                ),
            })
    if rows:
        if args.shard_index is not None:
            summary_name = (
                f"summary.shard-{args.shard_index:03d}-of-{args.num_shards:03d}.tsv"
            )
        else:
            summary_name = "summary.tsv"
        summary_path = output_root / summary_name
        summary_frame = pd.DataFrame(rows)
        if args.resume and skipped_complete_ids and summary_path.is_file():
            try:
                previous = pd.read_csv(summary_path, sep="\t", dtype={"case_id": str})
                if "case_id" in previous.columns:
                    previous = previous[
                        ~previous["case_id"].astype(str).isin(
                            summary_frame["case_id"].astype(str)
                        )
                    ]
                    summary_frame = pd.concat(
                        [previous, summary_frame], ignore_index=True, sort=False
                    )
            except (OSError, ValueError, pd.errors.ParserError):
                logger.warning(
                    "Existing summary could not be merged; writing results for "
                    "the pending cases only"
                )
        summary_frame.to_csv(summary_path, sep="\t", index=False)
        logger.info(f"Summary → {summary_path}")

    logger.info("Pipeline done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
