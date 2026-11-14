from __future__ import annotations

import json
import re
import logging, torch
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from raremind.core.config import AttrDict, cfg_get, retrieval_initial_top_k
from raremind.core.logging import setup_logger
from raremind.core.state import (
    PatientCaseState, NormalizedPhenotype, TemporalView, IncongruityInfo,
)
from raremind.core.utils import ensure_dir, write_json

from raremind.llm.vllm_client import VllmClient
from raremind.llm.vllm_vision_client import VllmVisionClient
from raremind.llm.vision_api_client import ApiVisionClient

from raremind.agents.text_agents import (
    run_phenotype_extractor_batch,
    run_demographics_extractor_batch,
    run_family_history_extractor_batch,
    run_testing_extractor_batch,
    run_gene_mentions_extractor_batch,
    run_stage1_text_extractors_batch,
)
from raremind.agents.vision_agents import (
    run_vision_extractor_batch,
    filter_vision_against_text,
)

from raremind.normalize.biolord_embedder import BioLordEmbedder
from raremind.normalize.hpo_ontology import HpoOntology
from raremind.normalize.normalizers import HpoNormalizer
from raremind.normalize.mondo_normalizer import MondoNormalizer
from raremind.normalize.temporal_parser import build_temporal_view
from raremind.normalize.inheritance_inference import infer_inheritance_prior
from raremind.normalize.family_history import sanitize_family_history
from raremind.normalize.incongruity_detector import detect_incongruity
from raremind.normalize.disease_id_mapper import DiseaseIdMapper

from raremind.kg.kg_loader import load_kg, load_hierarchy
from raremind.kg.kg_precompute import precompute_kg_index, KGIndex
from raremind.kg.grouping import (
    attach_group_lists,
    explode_group_memberships,
    hierarchy_memberships,
)
from raremind.genomics.adapters import discover_genomics_result, load_genomics_results
from raremind.pipeline.vision_prefetch import release_vision_client

from raremind.retrieval.hpo_retriever import retrieve_by_hpo
from raremind.retrieval.gene_retriever import retrieve_by_gene
from raremind.retrieval.cooccurrence_retriever import retrieve_by_cooccurrence
from raremind.retrieval.pubcase_finder import search_PubCaseFinder

from raremind.scoring.composite_ranker import score_candidates

from raremind.frontier.client import FrontierClient
from raremind.frontier.consultation import run_frontier_consultation

from raremind.reasoning.audit import run_audit_batch, apply_audit_multipliers
from raremind.reasoning.pairwise import run_pairwise_batch
from raremind.reasoning.rank_centrality import aggregate_rank
from raremind.reasoning.reconciliation import reconcile
from raremind.reasoning.final_fusion import apply_final_fusion
from raremind.reasoning.scorecard import (
    build_group_scorecard, collapse_reconciled_groups,
    format_scorecard_text, build_rank_trajectory,
)
from raremind.reasoning.case_signal import (
    build_case_signal_assessment,
    case_signal_gate_decision,
)
from raremind.reasoning.report_pdf import render_stage9_pdf
from raremind.reasoning.next_steps import (
    build_next_step_recommendations,
    RECOMMENDATION_COLUMNS,
    STAGE10_TABLE_COLUMNS,
    stage10_output_table,
)

logger = setup_logger("raremind")


SOURCE_PRIORITY = {
    "text": 0,
    "free_hpo": 1,
    "vision": 2,
}

# Only disease-specific clinical signals can establish or order diagnostic candidates.
# These fields represent phenotype, family, inheritance, genomic, literature,
# or other disease-specific clinical support.
CLINICAL_SIGNAL_COLUMNS = (
    "raw_phenotype_score",
    "raw_genotype_score",
    "raw_inheritance_score",
    "raw_family_evidence_score",
    "raw_pedigree_mode_score",
    "raw_cases_score",
    "raw_specific_signal_score",
    "raw_incongruity_match_score",
    "raw_cooccurrence_pairs_score",
    "raw_semantic_similarity_score",
    "raw_phenotype_profile_score",
    "raw_anchor_cluster_score",
)

CLINICAL_SCORE_COMPONENTS = (
    ("phenotype", "phenotype_score"),
    ("genotype", "genotype_score"),
    ("family_evidence", "family_evidence_score"),
    ("cases", "cases_score"),
    ("specific_signal", "specific_signal_score"),
    ("incongruity_match", "incongruity_match_score"),
    ("cooccurrence_pairs", "cooccurrence_pairs_score"),
    ("semantic_similarity", "semantic_similarity_score"),
    ("phenotype_profile", "phenotype_profile_score"),
    ("anchor_cluster", "anchor_cluster_score"),
)

DEFAULT_CLINICAL_SCORE_WEIGHTS = {
    "phenotype": 2.0,
    "genotype": 3.0,
    "family_evidence": 1.0,
    "cases": 1.0,
    "specific_signal": 0.5,
    "incongruity_match": 0.0,
    "cooccurrence_pairs": 0.5,
    "semantic_similarity": 1.0,
    "phenotype_profile": 3.75,
    "anchor_cluster": 0.5,
}


class RareMindHost:
    _STAGE8_RESUME_FILES = (
        "stage1_extraction.json",
        "stage2_patient_evidence.json",
        "stage3_composite_ranking.tsv",
        "stage5_audit_results.json",
        "stage6_pairwise_results_subtype.json",
        "stage8_reconciled.json",
        "stage8_final_fusion.tsv",
    )

    _CHECKPOINT_FILES = {
        2: ("stage1_extraction.json",),
        3: ("stage1_extraction.json", "stage2_patient_evidence.json"),
        4: ("stage1_extraction.json", "stage2_patient_evidence.json", "stage3_composite_ranking.tsv"),
        5: ("stage1_extraction.json", "stage2_patient_evidence.json", "stage3_composite_ranking.tsv"),
        6: (
            "stage1_extraction.json", "stage2_patient_evidence.json",
            "stage3_composite_ranking.tsv", "stage5_audit_results.json",
            "stage5_ranking_after_audit.tsv",
        ),
        7: (
            "stage1_extraction.json", "stage2_patient_evidence.json",
            "stage3_composite_ranking.tsv", "stage5_audit_results.json",
            "stage5_ranking_after_audit.tsv", "stage6_pairwise_results_subtype.json",
            "stage6_pairwise_results_group.json",
        ),
        8: (
            "stage1_extraction.json", "stage2_patient_evidence.json",
            "stage3_composite_ranking.tsv", "stage5_audit_results.json",
            "stage5_ranking_after_audit.tsv", "stage6_pairwise_results_subtype.json",
            "stage6_pairwise_results_group.json", "stage7_reranked_subtype.tsv",
            "stage7_reranked_group.tsv",
        ),
        9: _STAGE8_RESUME_FILES,
    }

    _CHECKPOINT_PRODUCER = {
        "stage1_extraction.json": 1,
        "stage2_patient_evidence.json": 2,
        "stage3_composite_ranking.tsv": 3,
        "stage5_audit_results.json": 5,
        "stage5_ranking_after_audit.tsv": 5,
        "stage6_pairwise_results_subtype.json": 6,
        "stage6_pairwise_results_group.json": 6,
        "stage7_reranked_subtype.tsv": 7,
        "stage7_reranked_group.tsv": 7,
        "stage8_reconciled.json": 8,
        "stage8_final_fusion.tsv": 8,
    }

    _TSV_REQUIRED_COLUMNS = {
        "stage3_composite_ranking.tsv": {"disease_id", "disease_name", "total_score"},
        "stage5_ranking_after_audit.tsv": {"disease_id", "disease_name"},
        "stage7_reranked_subtype.tsv": {"disease_id", "disease_name"},
        "stage7_reranked_group.tsv": {"disease_id", "disease_name"},
        "stage8_final_fusion.tsv": {"disease_id", "disease_name"},
    }

    def __init__(self, cfg: AttrDict):
        self.cfg = cfg
        self.kg: Dict[str, Dict[str, Any]] = {}
        self.kg_index: Optional[KGIndex] = None
        self.hpo: Optional[HpoOntology] = None
        self.hpo_normalizer: Optional[HpoNormalizer] = None
        self.mondo_normalizer: Optional[MondoNormalizer] = None
        self.embedder: Optional[BioLordEmbedder] = None
        self.text_llm: Optional[VllmClient] = None
        self.vision_llm: Optional[Any] = None
        self.frontier: Optional[FrontierClient] = None
        self.disease_mapper: Optional[DiseaseIdMapper] = None
        self.hierarchy: Dict[str, Any] = {}
        self.next_step_registry: Dict[str, List[Dict[str, Any]]] = {}

        self.prompt_dir = str(Path("configs/prompts"))

    # ---------------------------------------------------------------
    # One-time setup
    # ---------------------------------------------------------------
    def load(self) -> None:
        """Load KG, ontology, build indexes, load LLMs."""
        logger.info("=== RareMind host load ===")

        # Embedder (lazy-loaded model)
        self.embedder = BioLordEmbedder(
            model_name=self.cfg.normalization.embed_model,
            cache_dir=self.cfg.paths.cache_dir,
        )

        # HPO ontology
        self.hpo = HpoOntology(self.cfg.paths.hpo_obo)

        # KG
        self.kg = load_kg(self.cfg.paths.kg_path)
        self.hpo.compute_ic_from_kg(self.kg)

        # Lightweight offline LLM normalization of RareGraph action sentences.
        # Absence is non-fatal: Stage 10 records that it used lexical fallback.
        next_cfg = cfg_get(self.cfg, "next_steps", {})
        registry_path = str(cfg_get(next_cfg, "normalized_actions_path", "") or "").strip()
        if registry_path:
            path = Path(registry_path)
            if path.is_file():
                loaded = self._read_saved_json(path)
                if isinstance(loaded, dict) and isinstance(loaded.get("diseases"), dict):
                    loaded = loaded["diseases"]
                if isinstance(loaded, dict):
                    self.next_step_registry = {
                        str(key): value for key, value in loaded.items()
                        if isinstance(value, list)
                    }
                    logger.info(
                        "Loaded normalized RareGraph actions for %d diseases from %s",
                        len(self.next_step_registry), path,
                    )
            else:
                logger.warning(
                    "Normalized RareGraph action registry not found at %s; "
                    "Stage 10 will use lexical fallback", path,
                )

        # Precompute indexes
        self.kg_index = precompute_kg_index(self.kg, self.hpo)

        # Hierarchy
        if self.cfg.paths.hierarchy:
            self.hierarchy = load_hierarchy(self.cfg.paths.hierarchy)
        self._apply_hierarchy_groups()

        # HPO normalizer
        self.hpo_normalizer = HpoNormalizer(
            self.hpo, self.embedder,
            similarity_threshold=self.cfg.normalization.similarity_threshold,
        )
        self.hpo_normalizer.build_index()

        # Mondo normalizer (optional)
        if self.cfg.paths.full_mondo:
            self.mondo_normalizer = MondoNormalizer(
                self.cfg.paths.full_mondo, self.embedder,
                similarity_threshold=self.cfg.normalization.similarity_threshold,
            )
            self.mondo_normalizer.load()

        # Disease ID mapper
        self.disease_mapper = DiseaseIdMapper(
            omim2mondo_path=self.cfg.paths.omim2path,
            orphanet2mondo_path=self.cfg.paths.orphanet2path,
        )

        # Text LLM (required for Stage 1, 5, 6, 8)
        tcfg = self.cfg.models.text_llm
        self.text_llm = VllmClient(
            model_path=tcfg.model_name,
            temperature=tcfg.temperature,
            max_tokens=tcfg.max_tokens,
            tensor_parallel_size=torch.cuda.device_count(),#tcfg.tensor_parallel_size,
            gpu_memory_utilization= tcfg.gpu_memory_utilization,
            max_batch_size=tcfg.max_batch_size,
            enable_thinking=getattr(tcfg, "thinking", False),
        )

        # Vision LLM (optional)
        # Defer loading until first use to save memory when no image is provided.

        # Frontier client
        if self.cfg.frontier.enabled:
            self.frontier = FrontierClient(
                provider=self.cfg.frontier.provider,
                model_name=self.cfg.frontier.model_name,
                api_key_env=self.cfg.frontier.api_key_env,
                api_base_url=self.cfg.frontier.api_base_url,
                temperature=self.cfg.frontier.temperature,
                max_tokens=self.cfg.frontier.max_tokens,
                timeout_seconds=self.cfg.frontier.timeout_seconds,
                local_llm=self.text_llm if self.cfg.frontier.provider == "local" else None,
            )
            logger.info(f"Frontier client ready: provider={self.cfg.frontier.provider}")

        logger.info("=== RareMind host load complete ===")

    def _apply_hierarchy_groups(self) -> None:
        """Apply hierarchy.json group assignments to the KG index.

        The hierarchy file is keyed by disease MONDO ID and stores one or more
        aligned group_ids/group_names. Diseases missing from the file become
        singleton groups. Legacy singular records remain readable.
        """
        if not self.kg_index:
            return

        hierarchy = self.hierarchy or {}
        assigned = 0
        for did, disease_name in list(self.kg_index.disease_name.items()):
            record = hierarchy.get(did, {}) if isinstance(hierarchy, dict) else {}
            memberships = hierarchy_memberships(did, disease_name, record)
            group_ids = [gid for gid, _ in memberships]
            group_names = [name for _, name in memberships]
            self.kg_index.disease_groups[did] = group_ids
            self.kg_index.disease_group_names[did] = group_names
            self.kg_index.disease_group[did] = group_ids[0] if len(group_ids) == 1 else ""
            for group_id, group_name in memberships:
                # hierarchy.json supplies the positionally aligned canonical
                # display label for each group membership.
                self.kg_index.disease_name[group_id] = group_name
            assigned += 1

        logger.info(f"Applied MONDO hierarchy groups for {assigned} diseases")

    def _ensure_group_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach plural memberships while preserving one row per subtype."""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty or "disease_id" not in df.columns:
            return df
        if not self.kg_index:
            return df

        return attach_group_lists(df, self.kg_index)

    def _stage3_diagnostic_gate(
        self,
        candidate_pool: pd.DataFrame,
    ) -> tuple[pd.DataFrame, Dict[str, Any]]:
        """Return clinically eligible candidates and a deterministic gate audit.

        Demographics and other nonspecific score components cannot establish
        candidacy or influence diagnostic ordering. Flat clinically eligible
        score vectors are also non-rankable because their saved order is only
        a tie-breaking artifact.
        """
        pool = candidate_pool.copy()
        gate_cfg = cfg_get(self.cfg, "clinical_gate", {})
        tolerance = float(cfg_get(gate_cfg, "score_tolerance", 1e-12))
        if pool.empty or "total_score" not in pool.columns:
            gate = {
                "status": "stop",
                "predicted_class": "not_a_genetic_diagnostic_case",
                "reason_code": "no_stage3_candidates",
                "explanation": "Stage 3 produced no disease candidates.",
                "candidate_count": int(len(pool)),
                "clinically_supported_candidate_count": 0,
            }
            return pool.head(0).copy(), gate

        pool["pre_gate_total_score"] = pd.to_numeric(
            pool["total_score"], errors="coerce"
        ).fillna(0.0)
        weights = cfg_get(cfg_get(self.cfg, "scoring", {}), "weights", {})
        diagnostic_score = pd.Series(0.0, index=pool.index, dtype=float)
        used_score_components = []
        for weight_name, column in CLINICAL_SCORE_COMPONENTS:
            if column not in pool.columns:
                continue
            default_weight = DEFAULT_CLINICAL_SCORE_WEIGHTS.get(weight_name, 0.0)
            weight = float(cfg_get(weights, weight_name, default_weight))
            if weight_name == "family_evidence" and weight == 0.0:
                weight = float(cfg_get(weights, "inheritance", 0.0))
            diagnostic_score = diagnostic_score + weight * pd.to_numeric(
                pool[column], errors="coerce"
            ).fillna(0.0)
            if weight != 0.0:
                used_score_components.append({"column": column, "weight": weight})
        pool["diagnostic_score"] = diagnostic_score
        pool["removed_nonspecific_score"] = (
            pool["pre_gate_total_score"] - pool["diagnostic_score"]
        )
        # Every downstream stage reads total_score. Replace it with the
        # clinically admissible score so demographics cannot influence audit,
        # pairwise priors, reconciliation, fusion, or tie-breaking.
        pool["total_score"] = pool["diagnostic_score"]
        total = pool["diagnostic_score"]
        pre_gate_positive_mask = pool["pre_gate_total_score"].gt(tolerance)
        available = [column for column in CLINICAL_SIGNAL_COLUMNS if column in pool.columns]
        if available:
            matrix = pool[available].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            clinical_mask = matrix.gt(tolerance).any(axis=1)
        else:
            matrix = pd.DataFrame(index=pool.index)
            clinical_mask = pd.Series(False, index=pool.index)
        positive_mask = total.gt(tolerance)
        eligible_mask = positive_mask & clinical_mask
        eligible = pool.loc[eligible_mask].copy()
        eligible = eligible.sort_values(
            ["total_score", "disease_id"], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)
        eligible["rank"] = np.arange(1, len(eligible) + 1, dtype=int)

        supported_scores = pd.to_numeric(
            eligible.get("total_score", pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        flat = bool(
            len(supported_scores) > 1
            and float(supported_scores.max() - supported_scores.min()) <= tolerance
        )
        sources = sorted(
            column for column in available
            if not matrix.empty and matrix[column].gt(tolerance).any()
        )
        gate = {
            "status": "pass",
            "predicted_class": "genetic_diagnostic_case",
            "reason_code": "positive_non_demographic_clinical_signal",
            "explanation": (
                "At least one disease candidate has positive phenotype, family, "
                "inheritance, genomic, vision-derived phenotype, or other "
                "disease-specific clinical support."
            ),
            "candidate_count": int(len(pool)),
            "positive_total_score_count": int(positive_mask.sum()),
            "positive_pre_gate_total_score_count": int(pre_gate_positive_mask.sum()),
            "clinically_supported_candidate_count": int(eligible_mask.sum()),
            "demographics_only_or_nonspecific_count": int((positive_mask & ~clinical_mask).sum()),
            "nonpositive_score_count": int((~positive_mask).sum()),
            "clinical_signal_columns_present": available,
            "clinical_signal_sources_positive": sources,
            "diagnostic_score_components": used_score_components,
            "eligible_score_min": float(supported_scores.min()) if len(supported_scores) else None,
            "eligible_score_max": float(supported_scores.max()) if len(supported_scores) else None,
            "eligible_score_range": (
                float(supported_scores.max() - supported_scores.min())
                if len(supported_scores) else None
            ),
            "flat_score_tolerance": tolerance,
        }
        if eligible.empty:
            gate.update({
                "status": "stop",
                "predicted_class": "not_a_genetic_diagnostic_case",
                "reason_code": (
                    "no_positive_composite_score"
                    if not pre_gate_positive_mask.any()
                    else "demographics_only_or_nonspecific_signal"
                ),
                "explanation": (
                    "No candidate has positive disease-specific clinical support; "
                    "demographics or nonspecific components alone are insufficient."
                ),
            })
        elif flat:
            gate.update({
                "status": "stop",
                "predicted_class": "not_a_genetic_diagnostic_case",
                "reason_code": "flat_clinically_supported_scores",
                "explanation": (
                    "All clinically supported candidates have the same composite "
                    "score, so their order is not a meaningful diagnostic ranking."
                ),
            })
            eligible = eligible.head(0).copy()
        return eligible, gate

    def _write_terminal_no_signal_outputs(
        self,
        *,
        state: PatientCaseState,
        out_dir: Path,
        ranked_df: pd.DataFrame,
        gate: Dict[str, Any],
        terminal_kind: str = "diagnostic_gate",
    ) -> Dict[str, Any]:
        """Persist a complete, non-reranked terminal result for an enabled gate."""
        case_id = state.case_id
        case_signal_gate = terminal_kind == "case_signal_gate"
        terminal_status = (
            "terminal_case_signal_gate" if case_signal_gate
            else "terminal_no_diagnostic_signal"
        )
        marker_name = (
            "terminal_case_signal_gate.json" if case_signal_gate
            else "terminal_no_diagnostic_signal.json"
        )
        terminal = {
            "case_id": case_id,
            "status": terminal_status,
            "predicted_class": (
                state.case_signal.get("case_signal_class")
                if case_signal_gate else "not_a_genetic_diagnostic_case"
            ),
            "reason_code": gate.get("reason_code", "insufficient_diagnostic_signal"),
            "explanation": gate.get("explanation", "Insufficient diagnostic signal."),
            "interpretation_limit": (
                "This classifies the available input, not the patient's true genetic status."
            ),
            "diagnostic_gate": gate if not case_signal_gate else None,
            "case_signal_gate": gate if case_signal_gate else None,
            "case_signal": state.case_signal,
            "stopped_before_stage": 4,
            "skipped_stages": [4, 5, 6, 7, 8],
        }
        write_json(terminal, out_dir / marker_name)
        write_json({"status": "skipped_by_case_signal_gate" if case_signal_gate else "skipped_by_diagnostic_gate", "underranked": [], "overranked": []}, out_dir / "stage4_frontier_output.json")
        write_json([], out_dir / "stage5_audit_results.json")
        write_json([], out_dir / "stage6_pairwise_results_subtype.json")
        write_json([], out_dir / "stage6_pairwise_results_group.json")

        empty = ranked_df.head(0).copy()
        for column, dtype in (
            ("audit_plausibility", "object"), ("audit_multiplier", "float64"),
            ("adjusted_score", "float64"), ("adjusted_rank", "int64"),
            ("reranked_score_subtype", "float64"), ("reranked_rank_subtype", "int64"),
            ("reconciled_score", "float64"), ("reconciled_rank", "int64"),
            ("final_score", "float64"), ("final_rank", "int64"),
        ):
            if column not in empty:
                empty[column] = pd.Series(dtype=dtype)
        empty.to_csv(out_dir / "stage5_ranking_after_audit.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / "stage7_reranked_subtype.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / "stage8_reconciled_ranking.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / "stage8_final_fusion.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / "rank_trajectory.tsv", sep="\t", index=False)
        empty_group = self._aggregate_to_group(empty)
        empty_group.to_csv(out_dir / "stage7_reranked_group.tsv", sep="\t", index=False)
        empty_group.to_csv(out_dir / "stage8_final_group_ranking.tsv", sep="\t", index=False)
        empty_group.to_csv(out_dir / "stage9a_group_ranking.tsv", sep="\t", index=False)
        write_json({
            "status": terminal_status,
            "top_subtype": None,
            "top_group": None,
            "final_top_subtype": None,
            "final_ranking": {"enabled": False, "method": terminal_kind, "top_subtype": None},
            "method": terminal_kind,
        }, out_dir / "stage8_reconciled.json")
        report = {
            **terminal,
            "report_level": "case",
            "top_candidates": [],
            "synthesis_report": (
                f"Downstream diagnostic reranking was not run. {terminal['explanation']} "
                + (
                    "Stage 3.5 gating was explicitly enabled; the assessment remains a note-snapshot triage label, not a diagnosis."
                    if case_signal_gate else
                    "Demographics alone were not accepted as disease-specific evidence."
                )
            ),
        }
        write_json(report, out_dir / "stage9_reasoning_report.json")
        (out_dir / "stage9_reasoning_report.txt").write_text(
            report["synthesis_report"] + "\n", encoding="utf-8"
        )
        (out_dir / "stage9_reasoning_report.pdf").unlink(missing_ok=True)
        for stale_name in (
            "stage9a_group_reasoning_report.json", "stage9a_group_reasoning_report.txt",
            "stage9a_group_reasoning_report.pdf", "stage9b_subtype_reasoning_report.json",
            "stage9b_subtype_reasoning_report.txt", "stage9b_subtype_reasoning_report.pdf",
            "stage10_next_steps.json", "stage10_next_steps.txt",
            "stage10_next_step_evidence.tsv",
        ):
            (out_dir / stale_name).unlink(missing_ok=True)
        stage10_output_table(
            pd.DataFrame(columns=RECOMMENDATION_COLUMNS),
            case_id=case_id,
            status="stopped_by_case_signal_gate" if case_signal_gate else "not_a_genetic_diagnostic_case",
        ).to_csv(out_dir / "stage10_next_steps.tsv", sep="\t", index=False)
        return {
            "case_id": case_id,
            "status": terminal_status,
            "top": [],
            "output_dir": str(out_dir),
            "reconciled": {},
            "case_signal": state.case_signal,
            "next_steps": [],
            "diagnostic_gate": gate if not case_signal_gate else None,
            "case_signal_gate": gate if case_signal_gate else None,
        }

    def _stage3_group_diagnostic_gate(
        self,
        ranked_df: pd.DataFrame,
        gate: Dict[str, Any],
    ) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Reject a flat group-level projection as non-rankable.

        The publication endpoint is an exact disease-group rank. Subtype
        scores can vary while every group's best supported subtype has the
        same score; assigning sequential group ranks in that case would still
        be an arbitrary tie break.
        """
        group_df = self._aggregate_to_group(ranked_df)
        score_column = (
            "diagnostic_score" if "diagnostic_score" in group_df.columns
            else "total_score"
        )
        scores = (
            pd.to_numeric(group_df[score_column], errors="coerce").dropna()
            if score_column in group_df.columns else pd.Series(dtype=float)
        )
        tolerance = float(cfg_get(cfg_get(self.cfg, "clinical_gate", {}), "score_tolerance", 1e-12))
        score_range = float(scores.max() - scores.min()) if len(scores) else None
        gate = dict(gate)
        gate.update({
            "clinically_supported_group_count": int(len(group_df)),
            "eligible_group_score_min": float(scores.min()) if len(scores) else None,
            "eligible_group_score_max": float(scores.max()) if len(scores) else None,
            "eligible_group_score_range": score_range,
        })
        if (
            gate.get("status") == "pass"
            and len(scores) > 1
            and score_range is not None
            and score_range <= tolerance
        ):
            gate.update({
                "status": "stop",
                "predicted_class": "not_a_genetic_diagnostic_case",
                "reason_code": "flat_clinically_supported_group_scores",
                "explanation": (
                    "All clinically supported disease groups have the same "
                    "diagnostic score, so sequential group order is arbitrary."
                ),
            })
            ranked_df = ranked_df.head(0).copy()
            group_df = self._aggregate_to_group(ranked_df)
        return ranked_df, group_df, gate

    def _ensure_vision_llm(self) -> None:
        if self.vision_llm is None:
            vcfg = self.cfg.models.vision_llm
            vision_runtime = getattr(self.cfg, "vision", {})
            provider = str(getattr(vision_runtime, "provider", "local")).lower()
            if provider in {"local", "vllm"}:
                self.vision_llm = VllmVisionClient(
                    model_path=vcfg.model_name,
                    temperature=vcfg.temperature,
                    max_tokens=vcfg.max_tokens,
                    tensor_parallel_size=torch.cuda.device_count(),#vcfg.tensor_parallel_size,
                    gpu_memory_utilization=vcfg.gpu_memory_utilization,
                    max_batch_size=vcfg.max_batch_size,
                )
            elif provider in {"openrouter", "openai"}:
                self.vision_llm = ApiVisionClient(
                    provider=provider,
                    model_name=getattr(vision_runtime, "model_name", vcfg.model_name),
                    api_key_env=getattr(vision_runtime, "api_key_env", "OPENROUTER_API_KEY"),
                    api_base_url=getattr(vision_runtime, "api_base_url", "https://openrouter.ai/api/v1"),
                    temperature=vcfg.temperature,
                    max_tokens=vcfg.max_tokens,
                    timeout_seconds=getattr(vision_runtime, "timeout_seconds", 120),
                    max_batch_size=vcfg.max_batch_size,
                )
            else:
                raise ValueError(f"Unknown vision provider: {provider}")

    def _release_vision_llm(self) -> None:
        if self.vision_llm is not None:
            release_vision_client(self.vision_llm)
            self.vision_llm = None

    def _build_extracted_entities(self, stage1_out: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Flatten Stage 1 extractor outputs into an auditable entity list."""
        entities: List[Dict[str, Any]] = []
        list_fields = [
            ("text_phenotypes", "phenotype", "text"),
            ("vision_phenotypes", "phenotype", "vision"),
            ("free_hpo_mentions", "phenotype", "free_hpo"),
            ("family_history", "family_history", "text"),
            ("testing", "test", "text"),
            ("gene_mentions", "gene", "text"),
            ("vcf_summary", "gene", "genomics"),
        ]
        for field, entity_type, source in list_fields:
            for item in stage1_out.get(field, []) or []:
                if not isinstance(item, dict):
                    continue
                ent = dict(item)
                ent.setdefault("entity_type", entity_type)
                ent.setdefault("source", source)
                ent.setdefault("stage1_field", field)
                entities.append(ent)

        demographics = stage1_out.get("demographics")
        if isinstance(demographics, dict):
            for key in ("age", "sex", "ethnicity"):
                value = demographics.get(key)
                if value not in (None, "", {}, []):
                    entities.append({
                        "entity_type": "demographic",
                        "source": "text",
                        "stage1_field": "demographics",
                        "attribute": key,
                        "value": value,
                    })
        return entities

    def _deduplicate_normalized_hpo(
        self,
        items: List[NormalizedPhenotype],
    ) -> List[NormalizedPhenotype]:
        """Collapse repeated normalized HPO evidence before scoring.

        Present and negated mentions are kept separate because they represent
        different clinical assertions. For duplicates, prefer text/free-HPO over
        vision and then the higher normalizer confidence.
        """
        best: Dict[tuple[str, bool], NormalizedPhenotype] = {}

        def rank(item: NormalizedPhenotype) -> tuple[int, float, int]:
            source_rank = SOURCE_PRIORITY.get(str(item.source or ""), 9)
            evidence_len = len(re.sub(r"\s+", " ", str(item.evidence or "")).strip())
            return (source_rank, -float(item.score or 0.0), -evidence_len)

        for item in items:
            key = (str(item.hpo_id), bool(item.present))
            if key not in best or rank(item) < rank(best[key]):
                best[key] = item
        return list(best.values())

    # ---------------------------------------------------------------
    # Per-patient pipeline
    # ---------------------------------------------------------------
    @classmethod
    def checkpoint_file_is_valid(cls, path: str | Path) -> bool:
        """Return whether a saved prerequisite is readable and structurally usable."""
        path = Path(path)
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return False
            if path.suffix.lower() == ".json":
                with path.open(encoding="utf-8-sig") as handle:
                    payload = json.load(handle)
                return isinstance(payload, (dict, list))
            if path.suffix.lower() == ".tsv":
                frame = pd.read_csv(path, sep="\t", nrows=5)
                required = cls._TSV_REQUIRED_COLUMNS.get(path.name, set())
                return required.issubset(frame.columns) and (bool(len(frame)) or bool(required))
        except (
            OSError, ValueError, TypeError, UnicodeError,
            json.JSONDecodeError, pd.errors.ParserError,
        ):
            return False
        return True

    @classmethod
    def missing_checkpoint_files(
        cls, output_dir: str | Path, start_stage: int,
    ) -> List[str]:
        """Return artifacts required to begin at ``start_stage``.

        Stage 4 is intentionally represented by the Stage 3 checkpoint because
        the frontier consultation can be disabled and therefore may not produce
        a Stage 4 file. Missing optional Stage 3.5/4 files are reconstructed as
        empty or recomputed where appropriate.
        """
        folder = Path(output_dir)
        required = cls._CHECKPOINT_FILES.get(int(start_stage), ())
        return [
            name for name in required
            if not cls.checkpoint_file_is_valid(folder / name)
        ]

    @classmethod
    def recover_start_stage(
        cls, output_dir: str | Path, requested_start_stage: int,
    ) -> tuple[int, List[str]]:
        """Move a requested start backward only as far as invalid prerequisites.

        The requested stage remains unchanged when every prerequisite checkpoint
        is valid.  If one or more prerequisites are missing, empty, corrupt, or
        structurally incomplete, the earliest producer among those artifacts is
        returned so that it and all dependent downstream stages are rebuilt.
        """
        requested = int(requested_start_stage)
        missing = cls.missing_checkpoint_files(output_dir, requested)
        if not missing:
            return requested, []
        producers = [cls._CHECKPOINT_PRODUCER[name] for name in missing]
        return min([requested, *producers]), missing

    @classmethod
    def can_start_at_stage(cls, output_dir: str | Path, start_stage: int) -> bool:
        return not cls.missing_checkpoint_files(output_dir, start_stage)

    @staticmethod
    def _frontier_flags_from_output(out: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        flags: Dict[str, Dict[str, Any]] = {}
        for label, flag_type, category in (
            ("underranked", "underranked", "strong"),
            ("overranked", "overranked", "weak"),
        ):
            for item in (out or {}).get(label, []):
                if item.get("matched") and item.get("disease_id"):
                    flags[str(item["disease_id"])] = {
                        "flag_type": flag_type,
                        "category": category,
                        "lens": item.get("lens", ""),
                        "reasoning": item.get("reasoning", ""),
                    }
        return flags

    def _restore_patient_evidence_state(
        self,
        *,
        state: PatientCaseState,
        out_dir: Path,
        note_path: Optional[str],
        include_stage2: bool,
    ) -> None:
        """Restore Stage 1 and optionally Stage 2 into a live patient state."""
        s1 = self._read_saved_json(out_dir / "stage1_extraction.json")
        note_text = ""
        if note_path and Path(note_path).is_file():
            note_text = Path(note_path).read_text(encoding="utf-8")
        state.note_text = note_text or str(s1.get("note_text", ""))
        state.phenotype_mentions_text = s1.get("text_phenotypes", []) or []
        state.phenotype_mentions_vision = s1.get("vision_phenotypes", []) or []
        state.phenotype_mentions_free_hpo = s1.get("free_hpo_mentions", []) or []
        state.demographics = s1.get("demographics", {}) or {}
        state.family_history = sanitize_family_history(
            s1.get("family_history", []), note=state.note_text,
        )
        state.testing = s1.get("testing", []) or []
        state.gene_mentions = s1.get("gene_mentions", []) or []
        state.extraction_diagnostics = s1.get("extraction_diagnostics", {}) or {}
        state.family_history_sanitization = s1.get("family_history_sanitization", {}) or {}
        state.extracted_entities = s1.get("extracted_entities", []) or []
        state.vcf_summary = s1.get("vcf_summary", []) or []
        if not include_stage2:
            return

        s2 = self._read_saved_json(out_dir / "stage2_patient_evidence.json")
        state.demographics = s2.get("demographics", state.demographics) or {}
        state.family_history = sanitize_family_history(
            s2.get("family_history", state.family_history), note=state.note_text,
        )
        genes = s2.get("gene_evidence", {}) or {}
        state.gene_mentions = genes.get("gene_mentions", state.gene_mentions) or []
        state.vcf_summary = genes.get("vcf_summary", state.vcf_summary) or []
        phenotypes = list(s2.get("phenotypes", []))
        existing = {
            (p.get("hpo_id"), p.get("attribution"), p.get("present", True))
            for p in phenotypes if isinstance(p, dict)
        }
        for negated in s2.get("negated", []):
            item = {**negated, "present": False}
            key = (item.get("hpo_id"), item.get("attribution"), False)
            if key not in existing:
                phenotypes.append(item)
        state.normalized_hpo = [
            NormalizedPhenotype(**item) for item in phenotypes if isinstance(item, dict)
        ]
        state.inheritance_prior = s2.get("inheritance_prior", {}) or infer_inheritance_prior(
            state.family_history
        )
        state.temporal_view = TemporalView(**(s2.get("temporal_view", {}) or {}))
        state.incongruity = IncongruityInfo(**(s2.get("incongruity", {}) or {}))

    @staticmethod
    def _partial_result(
        *, case_id: str, out_dir: Path, completed_stage: int | float,
        top: List[Dict[str, Any]], case_signal: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            "case_id": case_id,
            "status": f"complete_through_stage{completed_stage}",
            "completed_through_stage": completed_stage,
            "top": top,
            "output_dir": str(out_dir),
            "reconciled": {},
            "case_signal": case_signal or {},
            "next_steps": [],
        }

    def run_patient(
        self,
        case_id: str,
        note_path: Optional[str] = None,
        image_path: Optional[str] = None,
        vcf_path: Optional[str] = None,
        free_hpo_path: Optional[str] = None,
        vision_json_path: Optional[str] = None,
        stage1_json_path: Optional[str] = None,
        genomics_result_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        control: bool = False,
        start_stage: int = 1,
        end_stage: int = 10,
        case_signal_only: bool = False,
    ) -> Dict[str, Any]:
        """Run a validated contiguous portion of RareMind.

        ``start_stage`` is the preferred starting point.  Invalid prerequisite
        checkpoints automatically move the effective start backward to their
        earliest producer; valid earlier checkpoints remain untouched.
        ``case_signal_only`` stops immediately after Stage 3.5.
        """
        out_dir = ensure_dir(output_dir or f"outputs/{case_id}")
        logger.info(f"=== Running case {case_id} ===")

        start_stage = int(start_stage)
        end_stage = int(end_stage)
        if control:
            start_stage, end_stage = 1, 3
            case_signal_only = False
        if start_stage < 1 or start_stage > 9:
            raise ValueError("start_stage must be between 1 and 9")
        if end_stage not in {2, 3, 8, 10}:
            raise ValueError("end_stage must be one of 2, 3, 8, or 10")
        if start_stage > end_stage and not (case_signal_only and start_stage == 4):
            raise ValueError(f"start_stage {start_stage} is after end_stage {end_stage}")
        requested_start = start_stage
        start_stage, invalid_prerequisites = self.recover_start_stage(
            out_dir, requested_start
        )
        if invalid_prerequisites:
            logger.warning(
                "Case %s requested Stage %s but invalid prerequisites require "
                "recovery from Stage %s: %s",
                case_id, requested_start, start_stage,
                ", ".join(invalid_prerequisites),
            )
        if start_stage == 9:
            return self.resume_patient_from_stage8(
                case_id=case_id,
                output_dir=str(out_dir),
                note_path=note_path,
                force_stage9_10=True,
            )
        logger.info(
            "Execution plan for %s: requested Stage %s, effective Stage %s, "
            "endpoint %s%s",
            case_id, requested_start, start_stage, end_stage,
            " (Stage 3.5 only)" if case_signal_only else "",
        )

        state = PatientCaseState(
            case_id=case_id,
            note_path=note_path,
            image_path=image_path,
            vcf_path=vcf_path,
            free_hpo_path=free_hpo_path,
        )

        # =================== STAGE 1 ===================
        if start_stage <= 1:
            logger.info("--- Stage 1: Multi-modal extraction ---")
            stage1_out = self._stage1_extraction(
                state,
                note_path,
                image_path,
                free_hpo_path,
                vision_json_path=vision_json_path,
                stage1_json_path=stage1_json_path,
                genomics_result_path=genomics_result_path,
            )
            write_json(stage1_out, out_dir / "stage1_extraction.json")
        else:
            logger.info("--- Stage 1: Restoring saved extraction ---")
            self._restore_patient_evidence_state(
                state=state, out_dir=out_dir, note_path=note_path,
                include_stage2=start_stage > 2,
            )

        # =================== STAGE 2 ===================
        if start_stage <= 2:
            logger.info("--- Stage 2: Normalization + post-processing ---")
            self._stage2_normalization(state)
            self._save_patient_evidence(state, out_dir)
        else:
            logger.info("--- Stage 2: Reusing saved normalized evidence ---")
        if end_stage == 2:
            return self._partial_result(
                case_id=case_id, out_dir=out_dir, completed_stage=2, top=[],
            )

        # =================== STAGE 3 ===================
        if start_stage <= 3:
            logger.info("--- Stage 3: Candidate retrieval + composite scoring ---")
            candidate_pool_df, cooccurrence_candidates = self._stage3_retrieval_scoring(state)
            candidate_pool_df = self._ensure_group_columns(candidate_pool_df)
            candidate_pool_df.to_csv(
                out_dir / "stage3_candidate_pool.tsv", sep="\t", index=False
            )
            ranked_df, diagnostic_gate = self._stage3_diagnostic_gate(candidate_pool_df)
            ranked_df = self._ensure_group_columns(ranked_df)
            ranked_df, original_group_df, diagnostic_gate = self._stage3_group_diagnostic_gate(
                ranked_df, diagnostic_gate
            )
            state.ranked = ranked_df
            ranked_df.to_csv(out_dir / "stage3_composite_ranking.tsv", sep="\t", index=False)
            original_group_df.to_csv(
                out_dir / "stage3_group_ranking.tsv", sep="\t", index=False
            )
            write_json(diagnostic_gate, out_dir / "stage3_diagnostic_gate.json")
        else:
            logger.info("--- Stage 3: Reusing saved original ranking ---")
            candidate_pool_path = out_dir / "stage3_candidate_pool.tsv"
            source_path = (
                candidate_pool_path
                if candidate_pool_path.is_file()
                else out_dir / "stage3_composite_ranking.tsv"
            )
            candidate_pool_df = pd.read_csv(source_path, sep="\t")
            candidate_pool_df = self._ensure_group_columns(candidate_pool_df)
            if not candidate_pool_path.is_file():
                candidate_pool_df.to_csv(candidate_pool_path, sep="\t", index=False)
            ranked_df, diagnostic_gate = self._stage3_diagnostic_gate(candidate_pool_df)
            ranked_df = self._ensure_group_columns(ranked_df)
            ranked_df, original_group_df, diagnostic_gate = self._stage3_group_diagnostic_gate(
                ranked_df, diagnostic_gate
            )
            state.ranked = ranked_df
            ranked_df.to_csv(
                out_dir / "stage3_composite_ranking.tsv", sep="\t", index=False
            )
            original_group_df.to_csv(
                out_dir / "stage3_group_ranking.tsv", sep="\t", index=False
            )
            write_json(diagnostic_gate, out_dir / "stage3_diagnostic_gate.json")
            cooccurrence_candidates = []

        if diagnostic_gate.get("status") == "pass":
            # A previous run of this folder may have terminated under an older
            # gate definition. Do not let that stale marker suppress the newly
            # eligible downstream run or its completion checks.
            (out_dir / "terminal_no_diagnostic_signal.json").unlink(missing_ok=True)

        # =================== STAGE 3.5 ===================
        logger.info("--- Stage 3.5: Case-signal assessment (non-gating by default) ---")
        case_signal_cfg = cfg_get(self.cfg, "case_signal", {})
        case_signal_path = out_dir / "stage3_5_case_signal.json"
        expected_case_signal_version = str(cfg_get(
            case_signal_cfg,
            "method_version",
            "raremind-case-signal-v4.0-guideline-grounded-triage",
        ))
        reuse_case_signal = False
        if start_stage > 3 and case_signal_path.is_file() and not case_signal_only:
            saved_case_signal = self._read_saved_json(case_signal_path)
            saved_version = str((saved_case_signal.get("method") or {}).get("version") or "")
            reuse_case_signal = bool(
                saved_version == expected_case_signal_version
                and "case_signal_class" in saved_case_signal
                and "diagnostic_rankability" in saved_case_signal
            )
            if reuse_case_signal:
                state.case_signal = saved_case_signal
            else:
                logger.info(
                    "Recomputing stale Stage 3.5 assessment (%s -> %s)",
                    saved_version or "unversioned",
                    expected_case_signal_version,
                )
        if (
            not reuse_case_signal
            and (
                bool(cfg_get(case_signal_cfg, "enabled", True))
                or bool(cfg_get(cfg_get(case_signal_cfg, "gating", {}), "enabled", False))
                or control or case_signal_only
            )
        ):
            state.case_signal = build_case_signal_assessment(
                patient_state=state,
                ranked_df=candidate_pool_df,
                hpo=self.hpo,
                config=case_signal_cfg,
                llm=self.text_llm,
                diagnostic_gate=diagnostic_gate,
            )
            write_json(state.case_signal, case_signal_path)

        case_signal_gate = case_signal_gate_decision(state.case_signal, case_signal_cfg)
        write_json(case_signal_gate, out_dir / "stage3_5_gate.json")

        if case_signal_only:
            logger.info(
                "=== Case %s done after requested Stage 3.5-only assessment ===",
                case_id,
            )
            return self._partial_result(
                case_id=case_id, out_dir=out_dir, completed_stage=3.5,
                top=ranked_df.head(5).to_dict("records"),
                case_signal=state.case_signal,
            )

        if control:
            control_summary = {
                "case_id": case_id,
                "status": "complete_through_stage3_5",
                "control_mode": True,
                "completed_stages": [1, 2, 3, 3.5],
                "stopped_before_stage": 4,
                "case_signal": state.case_signal,
            }
            write_json(control_summary, out_dir / "control_run_summary.json")
            logger.info(
                "=== Control case %s done after Stage 3.5; reranking and later stages skipped ===",
                case_id,
            )
            return {
                "case_id": case_id,
                "status": "complete_through_stage3_5",
                "control_mode": True,
                "top": ranked_df.head(5).to_dict("records"),
                "output_dir": str(out_dir),
                "reconciled": {},
                "case_signal": state.case_signal,
                "next_steps": [],
            }
        if case_signal_gate["triggered"]:
            logger.info(
                "=== Case %s stopped before Stage 4 by optional Stage-3.5 gate: %s ===",
                case_id, ", ".join(case_signal_gate["trigger_reasons"]),
            )
            (out_dir / "terminal_no_diagnostic_signal.json").unlink(missing_ok=True)
            return self._write_terminal_no_signal_outputs(
                state=state,
                out_dir=out_dir,
                ranked_df=ranked_df,
                gate=case_signal_gate,
                terminal_kind="case_signal_gate",
            )
        (out_dir / "terminal_case_signal_gate.json").unlink(missing_ok=True)

        # Stage 3.5 is non-gating by default. Only the explicit opt-in gate
        # above may stop the workflow; it never changes Stage 3 ranks.
        # Independently, a failed Stage-3 diagnostic gate stops the ranking
        # workflow that begins at Stage 4.
        if diagnostic_gate.get("status") != "pass":
            logger.info(
                "=== Case %s stopped before Stage 4 by Stage-3 diagnostic gate: %s ===",
                case_id,
                diagnostic_gate.get("reason_code"),
            )
            return self._write_terminal_no_signal_outputs(
                state=state,
                out_dir=out_dir,
                ranked_df=ranked_df,
                gate=diagnostic_gate,
            )
        if end_stage == 3:
            return self._partial_result(
                case_id=case_id, out_dir=out_dir, completed_stage=3,
                top=ranked_df.head(5).to_dict("records"),
                case_signal=state.case_signal,
            )

        # =================== STAGE 4 ===================
        if start_stage <= 4:
            logger.info("--- Stage 4: Frontier consultation (conditional) ---")
            frontier_output, frontier_flags = self._stage4_frontier(state, ranked_df, out_dir)
        else:
            logger.info("--- Stage 4: Reusing saved frontier consultation ---")
            frontier_path = out_dir / "stage4_frontier_output.json"
            frontier_output = (
                self._read_saved_json(frontier_path) if frontier_path.is_file() else {}
            )
            frontier_flags = self._frontier_flags_from_output(frontier_output)
        state.frontier_output = frontier_output

        # =================== STAGE 5 ===================
        if start_stage <= 5:
            logger.info("--- Stage 5: Audit ---")
            audit_results, ranking_after_audit = self._stage5_audit(
                state, ranked_df, frontier_flags
            )
            ranking_after_audit = self._ensure_group_columns(ranking_after_audit)
            write_json(audit_results, out_dir / "stage5_audit_results.json")
            ranking_after_audit.to_csv(
                out_dir / "stage5_ranking_after_audit.tsv", sep="\t", index=False
            )
        else:
            logger.info("--- Stage 5: Reusing saved audit ---")
            audit_results = self._read_saved_json(out_dir / "stage5_audit_results.json")
            ranking_after_audit = pd.read_csv(
                out_dir / "stage5_ranking_after_audit.tsv", sep="\t"
            )
            ranking_after_audit = self._ensure_group_columns(ranking_after_audit)
        state.audit_results = audit_results
        state.ranking_after_audit = ranking_after_audit

        # =================== STAGE 6 ===================
        group_ranked_df = self._aggregate_to_group(ranking_after_audit, frontier_flags)
        if start_stage <= 6:
            logger.info("--- Stage 6: Pairwise adjudication ---")
            pairwise_subtype = self._stage6_pairwise(
                state, ranking_after_audit, audit_results, frontier_flags, track="subtype"
            )
            write_json(pairwise_subtype, out_dir / "stage6_pairwise_results_subtype.json")
            pairwise_group = self._stage6_pairwise(
                state, group_ranked_df, audit_results, frontier_flags, track="group",
            ) if len(group_ranked_df) > 1 else []
            write_json(pairwise_group, out_dir / "stage6_pairwise_results_group.json")
        else:
            logger.info("--- Stage 6: Reusing saved pairwise adjudication ---")
            pairwise_subtype = self._read_saved_json(
                out_dir / "stage6_pairwise_results_subtype.json"
            )
            pairwise_group = self._read_saved_json(
                out_dir / "stage6_pairwise_results_group.json"
            )
        state.pairwise_results_subtype = pairwise_subtype
        state.pairwise_results_group = pairwise_group

        # =================== STAGE 7 ===================
        if start_stage <= 7:
            logger.info("--- Stage 7: Rank aggregation ---")
            reranked_subtype = aggregate_rank(
                ranking_after_audit, pairwise_subtype, self.cfg, track_name="subtype"
            )
            reranked_subtype = self._ensure_group_columns(reranked_subtype)
            reranked_subtype.to_csv(
                out_dir / "stage7_reranked_subtype.tsv", sep="\t", index=False
            )
            reranked_group = aggregate_rank(
                group_ranked_df, pairwise_group, self.cfg, track_name="group"
            ) if len(group_ranked_df) > 1 else group_ranked_df
            reranked_group.to_csv(
                out_dir / "stage7_reranked_group.tsv", sep="\t", index=False
            )
        else:
            logger.info("--- Stage 7: Reusing saved aggregated ranks ---")
            reranked_subtype = self._ensure_group_columns(pd.read_csv(
                out_dir / "stage7_reranked_subtype.tsv", sep="\t"
            ))
            reranked_group = pd.read_csv(
                out_dir / "stage7_reranked_group.tsv", sep="\t"
            )
        state.reranked_subtype = reranked_subtype
        state.reranked_group = reranked_group

        # =================== STAGE 8 ===================
        if start_stage <= 8:
            logger.info("--- Stage 8: Reconciliation ---")
            reconciled = reconcile(
                reranked_subtype, reranked_group, state, self.kg_index, self.cfg,
                llm=self.text_llm, prompt_dir=self.prompt_dir,
            )
            reconciled_df = reconciled.get("reconciled_df")
            if isinstance(reconciled_df, pd.DataFrame):
                reconciled_df = self._ensure_group_columns(reconciled_df)
                reconciled["reconciled_df"] = reconciled_df
                reconciled_df.to_csv(
                    out_dir / "stage8_reconciled_ranking.tsv", sep="\t", index=False
                )

                final_df, final_ranking = apply_final_fusion(reconciled_df, self.cfg)
                final_df = self._ensure_group_columns(final_df)
                reconciled["final_df"] = final_df
                reconciled["final_ranking"] = final_ranking
                reconciled["final_top_subtype"] = final_ranking.get("top_subtype")
                final_df.to_csv(
                    out_dir / "stage8_final_fusion.tsv", sep="\t", index=False
                )
                final_group_df = self._aggregate_to_group(final_df)
                final_group_df.to_csv(
                    out_dir / "stage8_final_group_ranking.tsv", sep="\t", index=False
                )
            else:
                reconciled["final_ranking"] = {
                    "enabled": False, "method": "unavailable", "top_subtype": None
                }
                reconciled["final_top_subtype"] = reconciled.get("top_subtype")

            state.reconciled = {
                "top_subtype": reconciled.get("top_subtype"),
                "top_group": reconciled.get("top_group"),
                "final_top_subtype": reconciled.get("final_top_subtype"),
                "final_ranking": reconciled.get("final_ranking"),
                "disagreement": reconciled.get("disagreement", False),
                "tiebreaker": reconciled.get("tiebreaker"),
                "method": reconciled.get("method", ""),
            }
            write_json(state.reconciled, out_dir / "stage8_reconciled.json")
        else:
            logger.info("--- Stage 8: Reusing saved final fusion ---")
            state.reconciled = self._read_saved_json(out_dir / "stage8_reconciled.json")
            final_df = self._ensure_group_columns(pd.read_csv(
                out_dir / "stage8_final_fusion.tsv", sep="\t"
            ))
            reconciled_df_path = out_dir / "stage8_reconciled_ranking.tsv"
            reconciled_df = (
                self._ensure_group_columns(pd.read_csv(reconciled_df_path, sep="\t"))
                if reconciled_df_path.is_file() else final_df.copy()
            )
            reconciled = {
                **state.reconciled,
                "reconciled_df": reconciled_df,
                "final_df": final_df,
            }

        if end_stage == 8:
            final_for_result = (
                reconciled.get("final_df")
                if isinstance(reconciled.get("final_df"), pd.DataFrame)
                else reranked_subtype
            )
            return self._partial_result(
                case_id=case_id, out_dir=out_dir, completed_stage=8,
                top=final_for_result.head(5).to_dict("records"),
                case_signal=state.case_signal,
            )

        # Build the deterministic Stage 10 recommendation scaffold before the
        # Stage 9 LLM call.  It is persisted only in Stage 10 below, but giving
        # the same rows to Stage 9 keeps the clinician-facing prose aligned with
        # the auditable recommendation table.
        next_cfg = cfg_get(self.cfg, "next_steps", {})
        recommendations = pd.DataFrame(columns=RECOMMENDATION_COLUMNS)
        selected_groups = pd.DataFrame()
        next_step_metadata: Dict[str, Any] = {}
        next_steps_enabled = bool(cfg_get(next_cfg, "enabled", True))

        # =================== STAGE 9 ===================
        logger.info("--- Stage 9: Group-level clinical synthesis ---")
        final_df_for_scorecard = (
            reconciled["final_df"] if isinstance(reconciled.get("final_df"), pd.DataFrame)
            else reconciled["reconciled_df"] if isinstance(reconciled.get("reconciled_df"), pd.DataFrame)
            else reranked_subtype
        )
        final_df_for_scorecard = self._ensure_group_columns(final_df_for_scorecard)
        if isinstance(reconciled.get("final_df"), pd.DataFrame):
            reconciled["final_df"] = final_df_for_scorecard
        elif isinstance(reconciled.get("reconciled_df"), pd.DataFrame):
            reconciled["reconciled_df"] = final_df_for_scorecard
        if next_steps_enabled:
            recommendations, _raw_actions, selected_groups, next_step_metadata = (
                build_next_step_recommendations(
                    final_df=final_df_for_scorecard,
                    kg=self.kg,
                    embedder=self.embedder,
                    disease_top_k=int(cfg_get(next_cfg, "disease_top_k", 10)),
                    subtype_rank_cutoff=int(cfg_get(next_cfg, "subtype_rank_cutoff", 30)),
                    action_top_k=int(cfg_get(next_cfg, "action_top_k", 10)),
                    department_top_k=int(cfg_get(next_cfg, "department_top_k", 5)),
                    fields=cfg_get(
                        next_cfg, "action_fields", ["testing", "initial_evaluations"]
                    ),
                    cluster_threshold=float(
                        cfg_get(next_cfg, "cluster_similarity_threshold", 0.82)
                    ),
                    normalized_actions=self.next_step_registry,
                )
            )
        structured_next_steps = recommendations.to_dict("records")
        # Stage 9 explains the actual final fusion output. It no longer builds a
        # second subtype report or collapses the pre-fusion reconciliation table.
        final_subtypes_for_group = self._ensure_group_columns(final_df_for_scorecard)
        final_group_path = out_dir / "stage8_final_group_ranking.tsv"
        group_report_ranking = (
            pd.read_csv(final_group_path, sep="\t")
            if final_group_path.is_file()
            else self._aggregate_to_group(final_subtypes_for_group)
        )
        group_report_ranking.to_csv(
            out_dir / "stage9a_group_ranking.tsv", sep="\t", index=False
        )
        group_scorecard = build_group_scorecard(
            state, group_report_ranking, final_subtypes_for_group, audit_results,
            reconciled, frontier_output,
            top_k=self.cfg.output.scorecard_top_k,
            kg=self.kg,
            llm=self.text_llm,
            pairwise_group=pairwise_group,
            pairwise_subtype=pairwise_subtype,
            synthesis_config=cfg_get(self.cfg, "stage9", {}),
            structured_next_steps=structured_next_steps,
        )
        state.group_scorecard = group_scorecard
        state.scorecard = group_scorecard
        group_scorecard["case_signal"] = state.case_signal
        if self.cfg.output.save_scorecard_json:
            write_json(group_scorecard, out_dir / "stage9_reasoning_report.json")
        if self.cfg.output.save_scorecard_txt:
            (out_dir / "stage9_reasoning_report.txt").write_text(
                format_scorecard_text(group_scorecard).rstrip() + "\n", encoding="utf-8"
            )
        if bool(cfg_get(self.cfg.output, "save_scorecard_pdf", True)):
            render_stage9_pdf(
                group_scorecard, out_dir / "stage9_reasoning_report.pdf",
                case_id=state.case_id, report_level="group",
            )
        for legacy_name in (
            "stage9a_group_reasoning_report.json", "stage9a_group_reasoning_report.txt",
            "stage9a_group_reasoning_report.pdf", "stage9b_subtype_reasoning_report.json",
            "stage9b_subtype_reasoning_report.txt", "stage9b_subtype_reasoning_report.pdf",
        ):
            (out_dir / legacy_name).unlink(missing_ok=True)

        # Rank trajectory
        if self.cfg.output.save_rank_trajectory:
            traj = build_rank_trajectory(
                ranked_df, audit_results, reranked_subtype, reconciled, frontier_output
            )
            traj.to_csv(out_dir / "rank_trajectory.tsv", sep="\t", index=False)

        # =================== STAGE 10 ===================
        logger.info("--- Stage 10: Next-test and next-step recommendations ---")
        next_steps_payload: Dict[str, Any]
        if next_steps_enabled:
            metadata = next_step_metadata
            next_steps_payload = {
                "case_id": case_id,
                "status": "complete",
                "metadata": metadata,
                "source_disease_groups": selected_groups[
                    [
                        column for column in (
                            "final_rank", "group_id", "group_name",
                            "disease_id", "disease_name",
                        ) if column in selected_groups.columns
                    ]
                ].to_dict("records"),
                "recommendations": recommendations.to_dict("records"),
            }
        else:
            next_steps_payload = {
                "case_id": case_id,
                "status": "disabled",
                "metadata": {},
                "source_disease_groups": [],
                "recommendations": [],
            }

        # Stage 10 has one concise clinician-facing artifact. Detailed subtype
        # provenance remains internal to aggregation and is not repeated per row.
        stage10_table = stage10_output_table(
            recommendations,
            case_id=case_id,
            status=next_steps_payload.get("status", "complete"),
        )
        for legacy_name in (
            "stage10_next_steps.json",
            "stage10_next_steps.txt",
            "stage10_next_step_evidence.tsv",
        ):
            (out_dir / legacy_name).unlink(missing_ok=True)
        stage10_table.to_csv(
            out_dir / "stage10_next_steps.tsv", sep="\t", index=False
        )

        logger.info(f"=== Case {case_id} done ===")

        return {
            "case_id": case_id,
            "top": group_scorecard.get("top_candidates", [])[:5],
            "output_dir": str(out_dir),
            "reconciled": state.reconciled,
            "case_signal": state.case_signal,
            "next_steps": next_steps_payload.get("recommendations", []),
        }

    @classmethod
    def can_resume_from_stage8(cls, output_dir: str | Path) -> bool:
        """Whether saved artifacts are sufficient to run only Stages 9–10."""
        folder = Path(output_dir)
        return all(
            cls.checkpoint_file_is_valid(folder / name)
            for name in cls._STAGE8_RESUME_FILES
        )

    @staticmethod
    def _read_saved_json(path: Path) -> Any:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle)

    @classmethod
    def _valid_saved_stage9(cls, path: Path) -> Optional[Dict[str, Any]]:
        if not path.is_file():
            return None
        try:
            value = cls._read_saved_json(path)
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(value, dict):
            return None
        if not str(value.get("synthesis_report", "")).strip():
            return None
        cards = value.get("top_candidates")
        if not isinstance(cards, list) or not cards:
            return None
        metadata = value.get("synthesis_metadata", {}) or {}
        if metadata.get("prompt_version") != "stage9_group_only_v4_final_fusion":
            return None
        if value.get("report_level") != "group":
            return None
        if (value.get("reconciled", {}) or {}).get("method") != "stage8_final_fusion_group_collapse":
            return None
        return value

    def _save_stage10_from_final_ranking(
        self,
        *,
        case_id: str,
        final_df: pd.DataFrame,
        out_dir: Path,
    ) -> List[Dict[str, Any]]:
        """Generate the single canonical Stage 10 TSV from a saved Final Rank."""
        next_cfg = cfg_get(self.cfg, "next_steps", {})
        recommendations = pd.DataFrame(columns=RECOMMENDATION_COLUMNS)
        status = "disabled"
        if bool(cfg_get(next_cfg, "enabled", True)):
            recommendations, _raw_actions, _selected_groups, _metadata = (
                build_next_step_recommendations(
                    final_df=final_df,
                    kg=self.kg,
                    embedder=self.embedder,
                    disease_top_k=int(cfg_get(next_cfg, "disease_top_k", 10)),
                    subtype_rank_cutoff=int(cfg_get(next_cfg, "subtype_rank_cutoff", 30)),
                    action_top_k=int(cfg_get(next_cfg, "action_top_k", 10)),
                    department_top_k=int(cfg_get(next_cfg, "department_top_k", 5)),
                    fields=cfg_get(
                        next_cfg, "action_fields", ["testing", "initial_evaluations"]
                    ),
                    cluster_threshold=float(
                        cfg_get(next_cfg, "cluster_similarity_threshold", 0.82)
                    ),
                    normalized_actions=self.next_step_registry,
                )
            )
            status = "complete"
        table = stage10_output_table(
            recommendations, case_id=case_id, status=status,
        )
        table.to_csv(out_dir / "stage10_next_steps.tsv", sep="\t", index=False)
        return recommendations.to_dict("records")

    def resume_patient_from_stage8(
        self,
        *,
        case_id: str,
        output_dir: str,
        note_path: Optional[str] = None,
        force_stage9_10: bool = False,
    ) -> Dict[str, Any]:
        """Resume a partially completed case without changing Stages 1–8.

        A valid Stage 9 JSON is reused and its text rendering is repaired when
        absent. Stage 10 is generated only when its canonical TSV is absent.
        ``force_stage9_10`` regenerates the coupled reporting bundle while
        leaving every Stage 1–8 artifact untouched.
        """
        out_dir = Path(output_dir)
        if not self.can_resume_from_stage8(out_dir):
            missing = [
                name for name in self._STAGE8_RESUME_FILES
                if not self.checkpoint_file_is_valid(out_dir / name)
            ]
            raise FileNotFoundError(
                f"Case {case_id} cannot resume at Stage 9; missing or invalid: "
                + ", ".join(missing)
            )

        s1 = self._read_saved_json(out_dir / "stage1_extraction.json")
        s2 = self._read_saved_json(out_dir / "stage2_patient_evidence.json")
        note_text = ""
        if note_path and Path(note_path).is_file():
            note_text = Path(note_path).read_text(encoding="utf-8")
        note_text = note_text or str(s1.get("note_text", ""))
        if not note_text.strip():
            raise ValueError(
                f"Case {case_id} has no recoverable source note for Stage 9 resume"
            )

        family_history = sanitize_family_history(
            s2.get("family_history", s1.get("family_history", [])),
            note=note_text,
        )
        genes = s2.get("gene_evidence", {}) or {}
        phenotypes = list(s2.get("phenotypes", []))
        for negated in s2.get("negated", []):
            item = {**negated, "present": False}
            key = (item.get("hpo_id"), item.get("attribution"), False)
            existing = {
                (p.get("hpo_id"), p.get("attribution"), p.get("present", True))
                for p in phenotypes if isinstance(p, dict)
            }
            if key not in existing:
                phenotypes.append(item)

        state = PatientCaseState(case_id=case_id, note_path=note_path)
        state.note_text = note_text
        state.phenotype_mentions_text = s1.get("text_phenotypes", []) or []
        state.phenotype_mentions_vision = s1.get("vision_phenotypes", []) or []
        state.demographics = s2.get("demographics", s1.get("demographics", {})) or {}
        state.family_history = family_history
        state.testing = s1.get("testing", []) or []
        state.gene_mentions = genes.get("gene_mentions", s1.get("gene_mentions", [])) or []
        state.extraction_diagnostics = s1.get("extraction_diagnostics", {}) or {}
        state.family_history_sanitization = s1.get("family_history_sanitization", {}) or {}
        state.extracted_entities = s1.get("extracted_entities", []) or []
        state.vcf_summary = genes.get("vcf_summary", s1.get("vcf_summary", [])) or []
        state.normalized_hpo = [
            NormalizedPhenotype(**item) for item in phenotypes if isinstance(item, dict)
        ]
        state.inheritance_prior = infer_inheritance_prior(family_history)
        state.temporal_view = TemporalView(**(s2.get("temporal_view", {}) or {}))
        state.incongruity = IncongruityInfo(**(s2.get("incongruity", {}) or {}))
        state.ranked = pd.read_csv(out_dir / "stage3_composite_ranking.tsv", sep="\t")

        case_signal_path = out_dir / "stage3_5_case_signal.json"
        resume_case_signal_cfg = cfg_get(self.cfg, "case_signal", {})
        expected_case_signal_version = str(cfg_get(
            resume_case_signal_cfg,
            "method_version",
            "raremind-case-signal-v4.0-guideline-grounded-triage",
        ))
        reuse_case_signal = False
        if case_signal_path.is_file():
            saved_case_signal = self._read_saved_json(case_signal_path)
            saved_version = str((saved_case_signal.get("method") or {}).get("version") or "")
            reuse_case_signal = bool(
                saved_version == expected_case_signal_version
                and "case_signal_class" in saved_case_signal
                and "diagnostic_rankability" in saved_case_signal
            )
            if reuse_case_signal:
                state.case_signal = saved_case_signal
        if not reuse_case_signal and (
            bool(cfg_get(resume_case_signal_cfg, "enabled", True))
            or bool(cfg_get(cfg_get(resume_case_signal_cfg, "gating", {}), "enabled", False))
        ):
            logger.info("--- Stage 3.5: Resume from saved Stage 3 ranking ---")
            diagnostic_gate_path = out_dir / "stage3_diagnostic_gate.json"
            saved_diagnostic_gate = (
                self._read_saved_json(diagnostic_gate_path)
                if diagnostic_gate_path.is_file() else None
            )
            state.case_signal = build_case_signal_assessment(
                patient_state=state,
                ranked_df=state.ranked,
                hpo=self.hpo,
                config=resume_case_signal_cfg,
                llm=self.text_llm,
                diagnostic_gate=saved_diagnostic_gate,
            )
            write_json(state.case_signal, case_signal_path)

        resume_case_signal_gate = case_signal_gate_decision(
            state.case_signal, resume_case_signal_cfg
        )
        write_json(resume_case_signal_gate, out_dir / "stage3_5_gate.json")
        if resume_case_signal_gate["triggered"]:
            return self._write_terminal_no_signal_outputs(
                state=state,
                out_dir=out_dir,
                ranked_df=state.ranked,
                gate=resume_case_signal_gate,
                terminal_kind="case_signal_gate",
            )
        (out_dir / "terminal_case_signal_gate.json").unlink(missing_ok=True)

        final_df = pd.read_csv(out_dir / "stage8_final_fusion.tsv", sep="\t")
        final_df = self._ensure_group_columns(final_df)
        if "final_rank" in final_df.columns:
            final_df = final_df.sort_values("final_rank", kind="stable").reset_index(drop=True)
        next_cfg = cfg_get(self.cfg, "next_steps", {})
        resume_recommendations = pd.DataFrame(columns=RECOMMENDATION_COLUMNS)
        if bool(cfg_get(next_cfg, "enabled", True)):
            resume_recommendations, _raw_actions, _selected_groups, _metadata = (
                build_next_step_recommendations(
                    final_df=final_df,
                    kg=self.kg,
                    embedder=self.embedder,
                    disease_top_k=int(cfg_get(next_cfg, "disease_top_k", 10)),
                    subtype_rank_cutoff=int(cfg_get(next_cfg, "subtype_rank_cutoff", 30)),
                    action_top_k=int(cfg_get(next_cfg, "action_top_k", 10)),
                    department_top_k=int(cfg_get(next_cfg, "department_top_k", 5)),
                    fields=cfg_get(
                        next_cfg, "action_fields", ["testing", "initial_evaluations"]
                    ),
                    cluster_threshold=float(
                        cfg_get(next_cfg, "cluster_similarity_threshold", 0.82)
                    ),
                    normalized_actions=self.next_step_registry,
                )
            )
        structured_next_steps = resume_recommendations.to_dict("records")
        audit_results = self._read_saved_json(out_dir / "stage5_audit_results.json")
        pairwise = self._read_saved_json(out_dir / "stage6_pairwise_results_subtype.json")
        reconciled = self._read_saved_json(out_dir / "stage8_reconciled.json")
        frontier_path = out_dir / "stage4_frontier_output.json"
        frontier = self._read_saved_json(frontier_path) if frontier_path.is_file() else {}
        state.audit_results = audit_results
        state.pairwise_results_subtype = pairwise
        state.reconciled = reconciled
        state.frontier_output = frontier

        final_subtypes_for_group = self._ensure_group_columns(final_df.copy())
        final_group_path = out_dir / "stage8_final_group_ranking.tsv"
        group_df = (
            pd.read_csv(final_group_path, sep="\t")
            if final_group_path.is_file()
            else self._aggregate_to_group(final_subtypes_for_group)
        )
        if not final_group_path.is_file():
            group_df.to_csv(final_group_path, sep="\t", index=False)
        group_df.to_csv(out_dir / "stage9a_group_ranking.tsv", sep="\t", index=False)
        pairwise_group_path = out_dir / "stage6_pairwise_results_group.json"
        pairwise_group = (
            self._read_saved_json(pairwise_group_path) if pairwise_group_path.is_file() else []
        )
        state.reranked_group = group_df
        state.pairwise_results_group = pairwise_group

        stage9_path = out_dir / "stage9_reasoning_report.json"
        group_scorecard = None if force_stage9_10 else self._valid_saved_stage9(stage9_path)
        if group_scorecard is None:
            logger.info("--- Stage 9: Resume group synthesis from saved Final Rank ---")
            group_scorecard = build_group_scorecard(
                state, group_df, final_subtypes_for_group, audit_results, reconciled, frontier,
                top_k=self.cfg.output.scorecard_top_k,
                kg=self.kg,
                llm=self.text_llm,
                pairwise_group=pairwise_group,
                pairwise_subtype=pairwise,
                synthesis_config=cfg_get(self.cfg, "stage9", {}),
                structured_next_steps=structured_next_steps,
            )
            write_json(group_scorecard, stage9_path)
        else:
            logger.info("Case %s: valid final-fusion group Stage 9 exists; reusing it", case_id)
        group_scorecard["case_signal"] = state.case_signal
        state.group_scorecard = group_scorecard
        state.scorecard = group_scorecard
        if self.cfg.output.save_scorecard_json:
            write_json(group_scorecard, stage9_path)
        if self.cfg.output.save_scorecard_txt:
            (out_dir / "stage9_reasoning_report.txt").write_text(
                format_scorecard_text(group_scorecard).rstrip() + "\n", encoding="utf-8"
            )
        if bool(cfg_get(self.cfg.output, "save_scorecard_pdf", True)):
            render_stage9_pdf(
                group_scorecard, out_dir / "stage9_reasoning_report.pdf",
                case_id=case_id, report_level="group",
            )
        for legacy_name in (
            "stage9a_group_reasoning_report.json", "stage9a_group_reasoning_report.txt",
            "stage9a_group_reasoning_report.pdf", "stage9b_subtype_reasoning_report.json",
            "stage9b_subtype_reasoning_report.txt", "stage9b_subtype_reasoning_report.pdf",
        ):
            (out_dir / legacy_name).unlink(missing_ok=True)

        stage10_path = out_dir / "stage10_next_steps.tsv"
        if stage10_path.is_file() and not force_stage9_10:
            stage10_table = pd.read_csv(stage10_path, sep="\t")
            output_types = set(stage10_table.get(
                "output_type", pd.Series(dtype=object)
            ).dropna())
            current_schema = set(STAGE10_TABLE_COLUMNS).issubset(stage10_table.columns)
            if current_schema and "investigation" in output_types:
                logger.info("Case %s: current Stage 10 exists; reusing it", case_id)
                next_steps = stage10_table[
                    stage10_table.get("action", pd.Series(index=stage10_table.index, dtype=object)).notna()
                ].to_dict("records")
            else:
                logger.info("Case %s: rebuilding legacy Stage 10 schema", case_id)
                next_steps = self._save_stage10_from_final_ranking(
                    case_id=case_id, final_df=final_df, out_dir=out_dir,
                )
        else:
            logger.info("--- Stage 10: Resume from saved Final Rank ---")
            next_steps = self._save_stage10_from_final_ranking(
                case_id=case_id, final_df=final_df, out_dir=out_dir,
            )

        logger.info("=== Case %s resumed without rerunning Stages 1–8 ===", case_id)
        return {
            "case_id": case_id,
            "top": group_scorecard.get("top_candidates", [])[:5],
            "output_dir": str(out_dir),
            "reconciled": reconciled,
            "case_signal": state.case_signal,
            "next_steps": next_steps,
        }
    # ===============================================================
    # Stage implementations
    # ===============================================================
    def _stage1_extraction(
        self,
        state: PatientCaseState,
        note_path: str,
        image_path: Optional[str],
        free_hpo_path: Optional[str],
        vision_json_path: Optional[str] = None,
        stage1_json_path: Optional[str] = None,
        genomics_result_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        # Text
        loaded_stage1_cache = False
        cache_path = Path(stage1_json_path) if stage1_json_path else None
        if cache_path and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                loaded_stage1_cache = True
                state.note_text = cached.get("note_text") or state.note_text
                state.phenotype_mentions_text = cached.get("text_phenotypes", []) or []
                state.demographics = cached.get("demographics", {}) or {}
                state.family_history = cached.get("family_history", []) or []
                state.testing = cached.get("testing", []) or []
                state.gene_mentions = cached.get("gene_mentions", []) or []
                state.extraction_diagnostics = cached.get("extraction_diagnostics", {}) or {}
                state.family_history_sanitization = cached.get("family_history_sanitization", {}) or {}
                state.extracted_entities = cached.get("extracted_entities", []) or []
                out.update(cached)
                out["stage1_cache_path"] = str(cache_path)

        if note_path and not loaded_stage1_cache:
            # Read note
            note_text = Path(note_path).read_text(encoding="utf-8")
            text_out = run_stage1_text_extractors_batch(
                self.text_llm, [note_text], self.prompt_dir
            )[0]
            phens = text_out["text_phenotypes"]
            demo = text_out["demographics"]
            fam = text_out["family_history"]
            tests = text_out["testing"]
            genes = text_out["gene_mentions"]
            
            state.note_text = note_text
            state.phenotype_mentions_text = phens if isinstance(phens, list) else []
            state.demographics = demo if isinstance(demo, dict) else {}
            state.family_history = fam if isinstance(fam, list) else []
            state.testing = tests if isinstance(tests, list) else []
            state.gene_mentions = genes if isinstance(genes, list) else []
            state.extraction_diagnostics = text_out.get("extraction_diagnostics", {}) or {}

            out["text_phenotypes"] = state.phenotype_mentions_text
            out["demographics"] = state.demographics
            out["family_history"] = state.family_history
            out["testing"] = state.testing
            out["gene_mentions"] = state.gene_mentions
            out["extraction_diagnostics"] = text_out.get("extraction_diagnostics", {})

        if note_path and not state.note_text:
            state.note_text = Path(note_path).read_text(encoding="utf-8")
        # Vision
        if image_path and Path(image_path).exists():
            vphens: List[Dict[str, Any]] = []
            cache_path = Path(vision_json_path) if vision_json_path else None
            if cache_path and cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    vphens = cached.get("vision_phenotypes_raw", [])
                elif isinstance(cached, list):
                    vphens = cached
                out["vision_prefetch_path"] = str(cache_path)
            else:
                self._ensure_vision_llm()
                vphens = run_vision_extractor_batch(
                    self.vision_llm, [image_path], self.prompt_dir
                )[0]
                vision_runtime = getattr(self.cfg, "vision", {})
                if getattr(vision_runtime, "unload_after_extraction", True):
                    self._release_vision_llm()
            vfiltered = filter_vision_against_text(vphens, state.phenotype_mentions_text)
            state.phenotype_mentions_vision = vfiltered
            out["vision_phenotypes"] = vfiltered

        # Free HPO list (optional): lines of "HP:xxx" or free text
        if free_hpo_path and Path(free_hpo_path).exists():
            lines = [
                term
                for l in Path(free_hpo_path).read_text(encoding="utf-8").splitlines()
                if l.strip()
                for term in l.strip().split(";")
                if term  # remove empty from trailing ";"
            ]
            free_mentions: List[Dict[str, Any]] = []
            for l in lines:
                free_mentions.append({
                    "mention": l,
                    "attribution": "patient",
                    "onset": None,
                    "evidence": "free HPO list",
                    "source": "free_hpo",
                })
            state.phenotype_mentions_free_hpo = free_mentions
            out["free_hpo_mentions"] = free_mentions

        # VCF/genomics: prefer completed Exomiser/RankVar/RankVar-like results.
        if vcf_path := state.vcf_path:
            p = Path(vcf_path)
            if p.exists():
                genomics_cfg = getattr(self.cfg, "genomics", {})
                analyzer = getattr(genomics_cfg, "vcf_analyzer", "auto")
                results_dir = getattr(genomics_cfg, "results_dir", "")
                result_path = (
                    Path(genomics_result_path)
                    if genomics_result_path
                    else discover_genomics_result(
                        state.case_id,
                        p,
                        analyzer=analyzer,
                        results_dir=results_dir or None,
                    )
                )
                if result_path and Path(result_path).exists():
                    state.vcf_summary = load_genomics_results(result_path, analyzer=analyzer)
                    out["vcf_summary"] = state.vcf_summary
                    out["vcf_result_path"] = str(result_path)
                    out["vcf_note"] = (
                        f"Loaded {len(state.vcf_summary)} normalized genomics rows "
                        f"from {result_path}."
                    )
                else:
                    out["vcf_summary"] = []
                    out["vcf_note"] = (
                        f"VCF present at {p}; no completed Exomiser/RankVar result found. "
                        "Genomics evidence is pending and was not scored."
                    )

        # Deterministic guardrail after both fresh extraction and cache loading:
        # accompaniment or relationship text alone cannot establish that a
        # relative is clinically affected.
        state.family_history, family_audit = sanitize_family_history(
            state.family_history, note=state.note_text, return_audit=True,
        )
        out["family_history"] = state.family_history
        state.family_history_sanitization = family_audit
        out["family_history_sanitization"] = family_audit
        out["extracted_entities"] = self._build_extracted_entities(out)
        state.extracted_entities = out["extracted_entities"]
        return out

    def _stage1_text_extraction_batch(
        self,
        cases: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Run Stage 1 text extractors for many cases in true vLLM batches."""
        note_cases = [
            case for case in cases
            if case.get("note_path") and Path(case["note_path"]).exists()
        ]
        if not note_cases:
            return {}

        notes = [Path(case["note_path"]).read_text(encoding="utf-8") for case in note_cases]
        text_outs = run_stage1_text_extractors_batch(self.text_llm, notes, self.prompt_dir)

        out: Dict[str, Dict[str, Any]] = {}
        for case, note_text, text_out in zip(note_cases, notes, text_outs):
            family_history, family_audit = sanitize_family_history(
                text_out["family_history"], note=note_text, return_audit=True,
            )
            payload = {
                "note_text": note_text,
                "text_phenotypes": text_out["text_phenotypes"],
                "demographics": text_out["demographics"],
                "family_history": family_history,
                "family_history_sanitization": family_audit,
                "testing": text_out["testing"],
                "gene_mentions": text_out["gene_mentions"],
                "extraction_diagnostics": text_out.get("extraction_diagnostics", {}),
            }
            payload["extracted_entities"] = self._build_extracted_entities(payload)
            out[case["case_id"]] = payload
        return out

    def precompute_stage1_extractions(
        self,
        cases: List[Dict[str, Any]],
        overwrite: bool = False,
    ) -> Dict[str, str]:
        """Batch Stage 1 text extraction and write per-case cache JSON files."""
        to_extract = []
        for case in cases:
            cache_path = Path(case["stage1_json_path"])
            if cache_path.exists() and not overwrite:
                continue
            if case.get("note_path"):
                to_extract.append(case)

        extracted = self._stage1_text_extraction_batch(to_extract)
        written: Dict[str, str] = {}
        for case in to_extract:
            case_id = case["case_id"]
            if case_id not in extracted:
                continue
            cache_path = Path(case["stage1_json_path"])
            write_json(extracted[case_id], cache_path)
            written[case_id] = str(cache_path)
        return written

    def _stage2_normalization(self, state: PatientCaseState) -> None:
        # Combine all phenotype sources
        all_mentions: List[Dict[str, Any]] = []
        for p in state.phenotype_mentions_text:
            q = dict(p)
            q.setdefault("source", "text")
            all_mentions.append(q)
        for p in state.phenotype_mentions_vision:
            q = dict(p)
            q.setdefault("source", "vision")
            all_mentions.append(q)
        for p in state.phenotype_mentions_free_hpo:
            q = dict(p)
            q.setdefault("source", "free_hpo")
            all_mentions.append(q)

        # Normalize
        normalized = self.hpo_normalizer.normalize(all_mentions, include_negated=True)
        # Convert to pydantic models
        state.normalized_hpo = []
        for n in normalized:
            state.normalized_hpo.append(NormalizedPhenotype(
                hpo_id=n["hpo_id"],
                hpo_name=n["hpo_name"],
                attribution=n.get("attribution", "patient"),
                score=float(n.get("score", 0.0)),
                source=n.get("source", "text"),
                mention=n.get("mention", ""),
                onset=n.get("onset"),
                evidence=n.get("evidence"),
                ic=float(n.get("ic", 0.0)),
                present=bool(n.get("present", True)),
            ))
        state.normalized_hpo = self._deduplicate_normalized_hpo(state.normalized_hpo)

        # Temporal view (over present phenotypes)
        present_list = [
            {"mention": n.mention, "hpo_id": n.hpo_id, "hpo_name": n.hpo_name, "onset": n.onset}
            for n in state.normalized_hpo if n.present
        ]
        tv = build_temporal_view(present_list)
        # age from demographics
        demo = state.demographics if isinstance(state.demographics, dict) else {}
        age_info = demo.get("age", {})
        if isinstance(age_info, dict):
            tv["age_at_presentation"] = age_info.get("value") or age_info.get("age_group")
        state.temporal_view = TemporalView(**tv)

        # Inheritance prior
        state.inheritance_prior = infer_inheritance_prior(state.family_history)

        # Incongruity
        state.incongruity = IncongruityInfo(**detect_incongruity(present_list, self.hpo))

    def _save_patient_evidence(self, state: PatientCaseState, out_dir: Path) -> None:
        pe = {
            "case_id": state.case_id,
            "demographics": state.demographics,
            "phenotypes": [n.model_dump() for n in state.normalized_hpo],
            "negated": [n.model_dump() for n in state.normalized_hpo if not n.present],
            "temporal_view": state.temporal_view.model_dump(),
            "inheritance_prior": state.inheritance_prior,
            "incongruity": state.incongruity.model_dump(),
            "gene_evidence": {
                "gene_mentions": state.gene_mentions,
                "vcf_summary": state.vcf_summary,
            },
            "family_history": state.family_history,
        }
        write_json(pe, out_dir / "stage2_patient_evidence.json")
        write_json(state.incongruity.model_dump(), out_dir / "stage2_incongruity.json")

    def _stage3_retrieval_scoring(
        self,
        state: PatientCaseState,
    ):
        present_hpos = [
            {"hpo_id": n.hpo_id, "mention": n.mention, "reliability": "high"}
            for n in state.normalized_hpo if n.present
        ]

        # Retrieval (union of 3 sources)
        hpo_candidates = retrieve_by_hpo(
            present_hpos, self.kg_index, self.hpo,
            expansion_mode=self.cfg.expansion.mode,
            max_depth=self.cfg.expansion.max_expansion_depth,
            low_ic_threshold=getattr(self.cfg.expansion, "low_ic_threshold", 3.5),
            medium_ic_threshold=getattr(self.cfg.expansion, "medium_ic_threshold", 5.0),
        )
        gene_candidates = retrieve_by_gene(
            state.gene_mentions,
            state.vcf_summary,
            self.kg_index,
            evidence_policy=getattr(
                getattr(self.cfg, "scoring", {}),
                "gene_evidence_policy",
                "negative_only",
            ),
        )
        cooc_candidates = retrieve_by_cooccurrence(
            present_hpos, self.kg_index, self.hpo,
        )

        # -- PubCaseFinder (optional, network) --
        pubcase_scores: Dict[str, float] = {}
        pubcase_gene_df = None
        if (
            getattr(self.cfg, "external", None) is not None
            and getattr(self.cfg.external, "pubcase_finder", None) is not None
            and self.cfg.external.pubcase_finder.enabled
            and present_hpos
        ):
            hpo_id_list = [p["hpo_id"] for p in present_hpos if p.get("hpo_id")]
            if hpo_id_list:
                try:
                    disease_df = search_PubCaseFinder(
                        query=hpo_id_list,
                        mode="disease",
                        max_results=self.cfg.external.pubcase_finder.max_results,
                        disease_mapper=self.disease_mapper,
                    )
                    state.public_disease_cases = disease_df
                    if disease_df is not None and not disease_df.empty and "MONDO_ID" in disease_df.columns:
                        # Normalize scores to [0, 1] for use as the cases_score component
                        raw = disease_df["Score"].astype(float).values
                        if raw.max() > 0:
                            norm = raw / raw.max()
                        else:
                            norm = raw
                        for mondo_id, s in zip(disease_df["MONDO_ID"].values, norm):
                            if mondo_id:
                                pubcase_scores[str(mondo_id)] = float(s)

                    pubcase_gene_df = search_PubCaseFinder(
                        query=hpo_id_list,
                        mode="gene",
                        max_results=self.cfg.external.pubcase_finder.max_results,
                        disease_mapper=None,
                    )
                    state.public_gene_cases = pubcase_gene_df
                except Exception as e:
                    logger.warning(f"PubCaseFinder call failed: {e}")

        all_ids = (
            set(hpo_candidates.keys())
            | set(gene_candidates.keys())
            | set(cooc_candidates.keys())
            | set(pubcase_scores.keys())
        )

        if not all_ids:
            # Preserve a broad candidate pool for later LLM reranking.  The
            # downstream diagnostic evaluation treats these zero-score rows as
            # unranked; they are not valid Original Stage-3 predictions.
            all_ids = set(list(self.kg_index.disease_name.keys())[: retrieval_initial_top_k(self.cfg)])

        # Cap by top_k
        all_ids = list(all_ids)
        
        # Score
        df = score_candidates(
            candidate_ids=all_ids,
            patient_state=state,
            kg=self.kg,
            kg_index=self.kg_index,
            hpo=self.hpo,
            cfg=self.cfg,
            hpo_normalizer=self.hpo_normalizer,
            cooccurrence_candidates=cooc_candidates,
            cases_scores=pubcase_scores,
        )

        # Keep full scored table here; downstream stages apply their own top-N cutoffs.
        df["rank"] = df.index + 1
        return df, cooc_candidates

    def _stage4_frontier(
        self,
        state: PatientCaseState,
        ranked_df: pd.DataFrame,
        out_dir: Path,
    ):
        if not self.cfg.frontier.enabled or self.frontier is None:
            logger.info("Frontier stage disabled in config")
            disabled_output = {
                "status": "disabled",
                "enabled": False,
                "underranked": [],
                "overranked": [],
            }
            # Replace any frontier-on checkpoint from an earlier run.  Without
            # this write, a later Stage-5+ resume could silently reload stale
            # frontier flags even though frontier is now disabled.
            write_json(disabled_output, out_dir / "stage4_frontier_output.json")
            return disabled_output, {}

        patient_evidence = {
            "demographics": state.demographics,
            "phenotypes": [n.model_dump() for n in state.normalized_hpo],
            "temporal_view": state.temporal_view.model_dump(),
            "gene_evidence": {
                "gene_mentions": state.gene_mentions,
                "vcf_summary": state.vcf_summary,
            },
            "family_history": state.family_history,
        }

        incongruity = state.incongruity.model_dump()

        out = run_frontier_consultation(
            self.frontier, patient_evidence, ranked_df, incongruity,
            self.cfg, self.prompt_dir,
        )

        # Build per-disease flags for downstream stages
        flags: Dict[str, Dict[str, Any]] = {}
        for e in out.get("underranked", []):
            if e.get("matched") and e.get("disease_id"):
                flags[e["disease_id"]] = {
                    "flag_type": "underranked",
                    "category": "strong",
                    "lens": e.get("lens", ""),
                    "reasoning": e.get("reasoning", ""),
                }
        for e in out.get("overranked", []):
            if e.get("matched") and e.get("disease_id"):
                flags[e["disease_id"]] = {
                    "flag_type": "overranked",
                    "category": "weak",
                    "lens": e.get("lens", ""),
                    "reasoning": e.get("reasoning", ""),
                }

        write_json(out, out_dir / "stage4_frontier_output.json")
        return out, flags

    def _stage5_audit(
        self,
        state: PatientCaseState,
        ranked_df: pd.DataFrame,
        frontier_flags: Dict[str, Dict[str, Any]],
    ):
        audit_results = run_audit_batch(
            self.text_llm, state, ranked_df, self.kg_index, self.cfg,
            self.prompt_dir, hpo=self.hpo, frontier_flags=frontier_flags,
        )
        ranking_after_audit = apply_audit_multipliers(ranked_df, audit_results)
        return audit_results, ranking_after_audit

    def _stage6_pairwise(
        self,
        state: PatientCaseState,
        ranked_df: pd.DataFrame,
        audit_results: List[Dict[str, Any]],
        frontier_flags: Dict[str, Dict[str, Any]],
        track: str = "subtype",
    ):
        return run_pairwise_batch(
            self.text_llm, state, ranked_df, audit_results,
            self.kg_index, self.kg, self.hpo, self.cfg, self.prompt_dir,
            frontier_flags=frontier_flags, track=track,
        )

    def _aggregate_to_group(
        self,
        subtype_df: pd.DataFrame,
        frontier_flags: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """Project unique subtypes to all memberships, then rank unique groups."""
        if not self.kg_index:
            return pd.DataFrame()

        frontier_flags = frontier_flags or {}
        if subtype_df is None or subtype_df.empty:
            return pd.DataFrame(columns=[
                "disease_id", "disease_name", "group_id", "group_name",
                "total_score", "adjusted_score", "final_score_group",
                "source_score_column", "best_member_rank", "source_rank_column",
                "audit_plausibility", "audit_multiplier", "audit_source",
                "n_members", "member_ids", "has_clinical_signal",
                "max_clinical_signal", "clinical_signal_sources",
                "diagnostic_score", "score_policy",
                "rank", "group_rank", "adjusted_rank",
            ])
        rows: List[Dict[str, Any]] = []
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        expanded = explode_group_memberships(subtype_df, self.kg_index)
        for _, r in expanded.iterrows():
            gid = str(r.get("group_id") or r["disease_id"])
            grouped.setdefault(gid, []).append(r.to_dict())

        for gid, members in grouped.items():
            def clinical_signal_value(member: Dict[str, Any], column: str) -> float:
                value = pd.to_numeric(member.get(column, 0.0), errors="coerce")
                return 0.0 if pd.isna(value) else float(value)

            # best member's adjusted score is the group's initial score
            score_col = next(
                (column for column in (
                    "final_score", "reconciled_score", "final_score_subtype",
                    "adjusted_score", "total_score",
                ) if column in members[0]),
                "total_score",
            )
            scores = [float(m.get(score_col, 0.0) or 0.0) for m in members]
            diagnostic_scores = [
                float(m.get("diagnostic_score", 0.0) or 0.0) for m in members
            ]
            rank_col = next(
                (column for column in (
                    "final_rank", "reconciled_rank", "reranked_rank_subtype",
                    "adjusted_rank", "rank",
                ) if column in members[0]),
                None,
            )
            member_ranks = [
                float(m.get(rank_col)) for m in members
                if rank_col and pd.notna(m.get(rank_col))
            ]
            plausibility_priority = {
                "strong": 4,
                "moderate": 3,
                "weak": 2,
                "not_audited": 1,
                "implausible": 0,
            }
            best_plausibility = max(
                (str(m.get("audit_plausibility", "not_audited")) for m in members),
                key=lambda value: plausibility_priority.get(value, 1),
                default="not_audited",
            )
            member_sources = [str(m.get("audit_source", "")) for m in members]
            if "frontier_underranked" in member_sources:
                audit_source = "frontier_underranked"
            elif "frontier_overranked" in member_sources:
                audit_source = "frontier_overranked"
            else:
                audit_source = next((source for source in member_sources if source), "")
            member_ids = list(dict.fromkeys(str(m.get("disease_id", "")) for m in members))
            signal_sources = sorted({
                column
                for column in CLINICAL_SIGNAL_COLUMNS
                if any(clinical_signal_value(m, column) > 1e-12 for m in members)
            })
            max_clinical_signal = max(
                (
                    clinical_signal_value(m, column)
                    for m in members
                    for column in CLINICAL_SIGNAL_COLUMNS
                ),
                default=0.0,
            )
            member_flag_types = {
                (frontier_flags.get(member_id) or {}).get("flag_type", "")
                for member_id in member_ids
            }
            if "underranked" in member_flag_types:
                audit_source = "frontier_underranked"
            elif "overranked" in member_flag_types and best_plausibility in {
                "weak",
                "implausible",
                "not_audited",
            }:
                audit_source = "frontier_overranked"
            group_name = self.kg_index.disease_name.get(gid, gid)
            rows.append({
                "disease_id": gid,
                "disease_name": group_name,
                "group_id": gid,
                "group_name": group_name,
                "total_score": max(scores) if scores else 0.0,
                "adjusted_score": max(scores) if scores else 0.0,
                "final_score_group": max(scores) if scores else 0.0,
                "source_score_column": score_col,
                "best_member_rank": min(member_ranks) if member_ranks else None,
                "source_rank_column": rank_col or "",
                "audit_plausibility": best_plausibility,
                "audit_multiplier": max(float(m.get("audit_multiplier", 1.0)) for m in members),
                "audit_source": audit_source,
                "n_members": len(member_ids),
                "member_ids": member_ids,
                "has_clinical_signal": bool(signal_sources),
                "max_clinical_signal": max_clinical_signal,
                "clinical_signal_sources": signal_sources,
                "diagnostic_score": (
                    max(diagnostic_scores) if diagnostic_scores else 0.0
                ),
                "score_policy": (
                    "non_demographic_clinical_only"
                    if "diagnostic_score" in members[0]
                    else "legacy_total_score"
                ),
            })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values(
            "adjusted_score", ascending=False, kind="stable"
        ).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["group_rank"] = df["rank"]
        df["adjusted_rank"] = df["rank"]
        return df

# Backward-compatible import alias. RareGraph now refers to the knowledge graph;
# new code should import RareMindHost.
RareGraphHost = RareMindHost
