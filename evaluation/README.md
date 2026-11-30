# RareMind disease-ranking evaluation

This folder evaluates saved RareMind **disease-group rankings**. It is a
CPU-only post-processing workflow: it never runs inference, modifies ranking
files, or exposes ground truth to RareMind.

## What is evaluated

Choose one ranking endpoint:

| `--ranking` | File read from each case folder | Meaning |
|---|---|---|
| `original` | `stage3_group_ranking.tsv` | Original Stage 3 disease-group rank |
| `final` | `stage8_final_group_ranking.tsv` | Final post-reranking disease-group rank |

Reported metrics include Top-1/3/5/10/30 accuracy, mean reciprocal rank,
resolved truth-rank coverage, median resolved rank, missing rankings, and
malformed ranking files. **Every case in the ground-truth file remains in the
denominator.** Missing or unranked cases are not silently excluded.

## Ground-truth format

Copy `ground_truth_template.tsv` and replace the example rows. Use one row per
RareMind output folder:

```text
case_id   mondo_id       diagnosis
case001   MONDO:0007301  cerebrocostomandibular syndrome
case002   MONDO:0010383  fragile X syndrome
```

- `case_id` must exactly equal the output folder name.
- `mondo_id` may contain one MONDO ID, a `|`/`;`-separated list, or a serialized
  JSON/Python list.
- `diagnosis` is optional and is retained for audit readability.
- Accepted ID-column aliases include `mondo`, `mondo_ids`, `true_mondo_ids`,
  and `ANCHOR_mondo`.
- Accepted case-column aliases include `sample_id`, `patient_id`, and `MRN`.

The evaluator also accepts the existing JSON form:

```json
{
  "case001": {"mondo_id": ["MONDO:0007301"]},
  "case002": {"mondo_id": ["MONDO:0010383"]}
}
```

For longitudinal cohorts with multiple output folders per patient, create one
truth row for every evaluated folder. Do not rely on implicit parsing of an MRN
from a compound folder name.

## Matching policy

The evaluator always uses `directional_label_compatible`. Each truth MONDO ID
is first converted through `hierarchy.json` to all aligned `group_ids`; if it
has no hierarchy entry, the ID itself is used. The policy then adds:

1. diseases connected by an authoritative RareGraph name/synonym; and
2. a more-specific candidate label only when it retains the complete truth
   concept.

Explicit deletion/duplication, gain/loss, deficiency/excess,
dominant/recessive, syndromic/nonsyndromic, and locus conflicts are rejected.
Labels containing these identity-sensitive qualifiers are kept at their exact
MONDO ID rather than collapsed into a potentially lossy hierarchy group. The
ranking is never changed. There is no matching-mode command-line argument.

### Matching examples

| Ground truth | Ranked candidate | Result | Reason |
|---|---|---|---|
| `infantile liver failure` (`MONDO:0000023`) | `liver failure` (`MONDO:0100192`) | Match | The hierarchy maps the truth disease to that group. |
| A disease name | A different MONDO ID carrying the same authoritative RareGraph synonym | Match | RareGraph identifies the labels as the same disease concept. |
| `autosomal dominant cerebellar ataxia` | `autosomal dominant cerebellar ataxia type I` | Match | The candidate is more specific and retains every meaningful truth-label token. |
| `autosomal dominant cerebellar ataxia type I` | `autosomal dominant cerebellar ataxia` | No match | Directional matching does not replace a specific truth label with a broader candidate. |
| `22q11.2 deletion syndrome` | `22q11.2 duplication syndrome` | No match | Deletion and duplication conflict. |
| `autosomal dominant cerebellar ataxia` | `autosomal recessive cerebellar ataxia` | No match | Dominant and recessive inheritance conflict. |
| `syndromic intellectual disability` | `nonsyndromic intellectual disability` | No match | Syndromic and nonsyndromic labels conflict. |
| `22q11.2 deletion syndrome` | `15q11.2 deletion syndrome` | No match | The explicit loci conflict. |

When several compatible targets appear in a ranking, the evaluator reports the
best (lowest) rank and records the winning rule in `match_method`.

## Run locally

Final rank:

```bash
bash evaluation/run_disease_ranking_evaluation.sh \
  --results-dir outputs/demo \
  --ground-truth evaluation/ground_truth_template.tsv \
  --hierarchy data/mondo/hierarchy.json \
  --kg data/knowledge_graph/RareGraph.json \
  --ranking final \
  --top-k 1,3,5,10,30 \
  --output-dir evaluation_results/demo/final
```

Original rank:

```bash
bash evaluation/run_disease_ranking_evaluation.sh \
  --results-dir outputs/demo \
  --ground-truth evaluation/ground_truth_template.tsv \
  --hierarchy data/mondo/hierarchy.json \
  --kg data/knowledge_graph/RareGraph.json \
  --ranking original \
  --output-dir evaluation_results/demo/original
```

## Submit with SLURM

No GPU is required:

```bash
mkdir -p logs
sbatch --job-name=raremind-eval --cpus-per-task=2 --mem=16G \
  --time=04:00:00 --output=logs/raremind-eval-%j.out \
  --wrap="bash evaluation/run_disease_ranking_evaluation.sh \
    --results-dir outputs/demo \
    --ground-truth evaluation/ground_truth_template.tsv \
    --hierarchy data/mondo/hierarchy.json \
    --kg data/knowledge_graph/RareGraph.json \
    --ranking final \
    --output-dir evaluation_results/demo/final"
```

## Outputs

- `disease_ranking_summary.tsv`: cohort-level metrics.
- `disease_ranking_per_case.tsv`: case-level truth rank, match method, matched
  group, missing/invalid output status, and Top-K indicators.
- `evaluation_config.json`: paths and evaluation policy used for the run.

## Tests and specialties

Stage 10 investigations and specialties should **not** be scored against the
disease-label file. They require observed-action ground truth in a long table,
ideally with:

```text
case_id | action_type | documented_action | canonical_action | department | event_date | source
```

Recommended future endpoints are patient-level any concordant test, reference
test recall, and department/referral Top-K concordance. Test matching can use
exact canonical matches plus a prespecified semantic threshold; specialty
matching should use the controlled department vocabulary. Until those labels
are curated or independently extracted and validated, the evaluator deliberately
reports disease ranking only.
