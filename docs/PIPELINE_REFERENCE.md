# RareMind pipeline reference

This document contains implementation details intentionally omitted from the concise project landing page. RareMind is the inference pipeline; RareGraph is its structured rare-disease knowledge graph.

## Stage-by-stage behavior

### Stage 1 — Multimodal extraction

Local extraction agents read the clinical note for patient phenotypes, explicitly negated findings, demographics, family history, prior testing, and gene mentions. Optional image findings, free HPO input, and completed genomic-ranking results retain their source. Family members without a documented disease, phenotype, or gene are removed during sanitization.

**Outputs:** `stage1_extraction.json`, `stage1_text_prefetch.json`, and optionally `stage1_vision_prefetch.json`.

### Stage 2 — Normalization and post-processing

Extracted findings are normalized to HPO, deduplicated, separated into present and negated evidence, and assigned to the patient or an explicitly described relative. RareMind builds temporal evidence, an inheritance prior, sanitized family history, gene/variant evidence, and cross-source incongruity.

**Outputs:** `stage2_patient_evidence.json`, `stage2_incongruity.json`.

### Stage 3 — Candidate retrieval and Original Rank

RareGraph candidates are retrieved through phenotype, gene, co-occurrence, case-based, and semantic channels. Composite scoring combines phenotype compatibility, negation, genotype, inheritance, family evidence, prior cases, specificity, semantic similarity, phenotype-profile coverage, and generic-disease safeguards. Subtype candidates remain unique. Their aligned plural `group_ids`/`group_names` are projected into a separate group ranking.

**Outputs:** `stage3_candidate_pool.tsv`, `stage3_composite_ranking.tsv`, `stage3_group_ranking.tsv`, `stage3_diagnostic_gate.json`.

### Stage 3.5 — Case-signal assessment

This non-gating assessment asks whether the available snapshot supports a genetic/rare-disease signal, an acquired/control signal, or insufficient information. It uses structured Stages 1–3 evidence but does not receive candidate names, candidate ranks, ground truth, identifiers, or absolute dates. Diagnostic rankability, testing support, confidence, and review status remain separate concepts. The optional operational gate is disabled by default.

**Output:** `stage3_5_case_signal.json`.

### Stage 4 — Optional frontier consultation

When enabled, a local or approved external second-opinion model reviews configured ambiguity, incongruity, or weak-specificity triggers. It may flag potentially under- or over-ranked candidates but does not independently replace the ranking.

**Output when triggered:** `stage4_frontier_output.json`.

### Stage 5 — Evidence audit

Leading candidates are evaluated against normalized patient evidence and RareGraph. Supporting evidence, genuine contradictions, and clinically relevant but undocumented expected evidence are recorded separately. Undocumented evidence is uncertainty—not absence.

**Outputs:** `stage5_audit_results.json`, `stage5_ranking_after_audit.tsv`.

### Stage 6 — Pairwise adjudication

Plausible candidates are directly compared using patient evidence, candidate audits, RareGraph, and optional frontier flags. Unique subtype and disease-group tracks are handled separately. A subtype is not duplicated merely because it maps to multiple groups.

**Outputs:** `stage6_pairwise_results_subtype.json`, `stage6_pairwise_results_group.json`.

### Stage 7 — Rank aggregation

Pairwise verdicts are aggregated into coherent subtype- and disease-group rankings while retaining audit-adjusted score information.

**Outputs:** `stage7_reranked_subtype.tsv`, `stage7_reranked_group.tsv`.

### Stage 8 — Reconciliation and Final Rank

Subtype and group tracks are reconciled. Final fusion combines original composite evidence with the reconciled reasoning score rather than discarding the Original Rank. `final_rank` is the canonical endpoint used by reporting and retrospective Final Rank evaluation.

**Outputs:** `stage8_reconciled.json`, `stage8_reconciled_ranking.tsv`, `stage8_final_fusion.tsv`, `stage8_final_group_ranking.tsv`.

### Stage 9 — Group-level clinical synthesis

Stage 9 does not rerank. It produces a patient summary, sanitized family-history assessment, Top-10 group differential, candidate assessments, differential synthesis, and prioritized next steps. Missing documentation does not drive negative conclusions. The current implementation synthesizes disease groups rather than a second subtype report.

**Outputs:** `stage9a_group_ranking.tsv`, `stage9_reasoning_report.json`, `stage9_reasoning_report.txt`, `stage9_reasoning_report.pdf`.

### Stage 10 — Investigations and specialties

The final Top-10 disease groups define the action candidates. RareGraph testing and initial-evaluation actions are pooled from the selected group and its represented subtypes within the configured subtype-rank frontier. Actions are normalized, clustered with BioLORD, deduplicated within each group, and weighted once by reciprocal group rank. The output contains prioritized investigations and responsible specialties. A literal referral is asserted only for explicit referral/consultation evidence.

The optional offline `raregraph_next_steps_normalized.json` registry provides canonical test names and departments. When absent, the pipeline records use of its lexical/rule-based fallback.

**Output:** `stage10_next_steps.tsv`.

## Execution controls

| Workflow | Endpoint |
|---|---:|
| `extract` | Stage 2 |
| `rank-original` | Stage 3 |
| `case-signal` | Stage 3.5 only, with prerequisite recovery |
| `rank-final` | Stage 8 |
| `all` | Stage 10 |

### Resume

`--resume` performs a lightweight endpoint preflight before model loading. Cases already complete for the selected workflow are removed from the worklist. Missing, empty, corrupt, or schema-incompatible prerequisites move only the affected case back to the earliest stage required for recovery.

### Start and force

- `--start-stage N` requests reuse of valid earlier checkpoints. Missing prerequisites are reconstructed automatically.
- `--force-stages 6` recomputes Stage 6 and dependent stages within the selected workflow.
- Stages 9 and 10 are a coupled reporting bundle; requesting or forcing Stage 10 begins at Stage 9.
- Forced-stage runs intentionally bypass normal completed-case exclusion.

### Sharding

Without an array, `run_agents.sh` processes the complete dataset. In a SLURM array, every case is assigned deterministically to one shard. Use a fixed `--n_shards N` when splitting one dataset across clusters; otherwise each cluster may interpret its local array as a separate complete sharding plan.

Example five-way array:

```bash
sbatch --array=1-5 ... --wrap="bash scripts/run_agents.sh \
  --input_dir inputs --dataset demo --output_dir outputs \
  --workflow all --resume --n_shards 5"
```

## Complete per-case artifact map

```text
outputs/<dataset>/<case_id>/
├── stage1_text_prefetch.json
├── stage1_vision_prefetch.json              optional
├── stage1_extraction.json
├── stage2_patient_evidence.json
├── stage2_incongruity.json
├── stage3_candidate_pool.tsv
├── stage3_composite_ranking.tsv
├── stage3_group_ranking.tsv
├── stage3_diagnostic_gate.json
├── stage3_5_case_signal.json
├── stage4_frontier_output.json              optional
├── stage5_audit_results.json
├── stage5_ranking_after_audit.tsv
├── stage6_pairwise_results_subtype.json
├── stage6_pairwise_results_group.json
├── stage7_reranked_subtype.tsv
├── stage7_reranked_group.tsv
├── stage8_reconciled.json
├── stage8_reconciled_ranking.tsv
├── stage8_final_fusion.tsv
├── stage8_final_group_ranking.tsv
├── stage9a_group_ranking.tsv
├── stage9_reasoning_report.json
├── stage9_reasoning_report.txt
├── stage9_reasoning_report.pdf
├── stage10_next_steps.tsv
└── rank_trajectory.tsv
```

Subtype ranking artifacts remain one row per unique disease. `group_ids` and `group_names` are positionally aligned JSON arrays because one subtype may map to multiple meaningful groups. Group-ranking files expand those memberships and aggregate to one row per unique group.

## Evaluation boundaries

Inference never receives cohort truth labels or future documented tests. Group-level Original and Final Rank evaluation is implemented in `evaluation/`. Clinical-impact analyses—including diagnostic lead time, utilization, clinician differentials, ruled-out diagnoses, and observed next-test concordance—remain in `clinical_impact_analyses/`.

## Network and privacy

Text and vision inference are local by default. PubCaseFinder requires outbound access when enabled. External frontier or vision providers must not receive protected health information without an explicitly approved governance pathway.
