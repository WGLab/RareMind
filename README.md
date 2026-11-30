# 🧬 RareMind

### From multimodal patient evidence to ranked rare-disease hypotheses and actionable next steps

RareMind is a locally deployable, multi-agent clinical reasoning pipeline grounded in **RareGraph**, the structured rare-disease knowledge graph developed for this project. It converts clinical notes, phenotype terms, images, and genomic evidence into:

- a ranked rare-disease differential;
- clinician-readable explanations for the leading diagnoses;
- prioritized next tests and evaluations; and
- the specialties or referral services responsible for those actions.

> **Pipeline:** RareMind  
> **Knowledge graph:** RareGraph  
> **Default model:** `Qwen/Qwen3-8B`  
> **Default workflow:** Stages 1–10, from extraction through clinical recommendations

---

## ✨ What RareMind does

- 📝 Extracts phenotypes, negated findings, demographics, family history, prior testing, and genes from clinical notes
- 🖼️ Incorporates phenotype evidence from medical images when available
- 🧬 Accepts structured HPO terms and completed genomic-ranking results
- 🔗 Grounds retrieval and reasoning in RareGraph, HPO, MONDO, OMIM, and Orphanet
- 🤖 Audits evidence, compares candidates, and reconciles subtype- and disease-group rankings
- 📊 Preserves the Original Rank, Final Rank, and major reasoning transitions
- 🩺 Produces a readable Top-10 disease-group differential
- 🧪 Recommends normalized next tests and initial evaluations
- 👩‍⚕️ Identifies responsible specialties and explicit referrals when supported by RareGraph

RareMind is designed for auditable clinical research: ground-truth diagnoses and future observed tests are used only for retrospective evaluation and never during patient inference.

---

## 🧭 Pipeline overview

| Stage | Purpose | Main result |
|---:|---|---|
| 1 | Multimodal extraction | Clinical findings, family history, testing, genes, and image evidence |
| 2 | Ontology normalization | Normalized HPO evidence, temporal context, inheritance, and incongruity |
| 3 | Retrieval and composite scoring | Original subtype and disease-group rankings |
| 3.5 | Case-signal assessment | Genetic/rare-disease, acquired/control, or insufficient-information signal |
| 4 | Optional frontier consultation | Targeted second opinion for selected ambiguous cases |
| 5 | Evidence audit | Supporting, contradictory, and unresolved expected evidence |
| 6 | Pairwise adjudication | Direct comparisons among plausible candidates |
| 7 | Rank aggregation | Aggregated subtype and disease-group rankings |
| 8 | Reconciliation and fusion | Canonical Final Rank |
| 9 | Clinical synthesis | Patient summary and readable Top-10 differential |
| 10 | Next-step synthesis | Top investigations, responsible specialties, and supported referrals |

Detailed stage logic, resume behavior, sharding, and the complete artifact list are documented in the [Pipeline reference](docs/PIPELINE_REFERENCE.md).

---

## 📦 Installation

RareMind is tested on **Linux with Python 3.11 and an NVIDIA GPU**. Local model inference uses PyTorch and vLLM; their binary builds must match each other and must be supported by the GPU-node NVIDIA driver. A prebuilt vLLM wheel does **not** require a local CUDA toolkit or `nvcc`.

Clone the repository and run all remaining commands from its root:

```bash
git clone https://github.com/WGLab/RareMind.git
cd RareMind

conda create -n raremind python=3.11 -y
conda activate raremind
python -m pip install --upgrade pip uv

# Install the tested CUDA 12.9 stack explicitly. This is safe to run on a
# GPU-less login node; the NVIDIA driver is needed later, when inference runs.
uv pip install -r requirements.txt \
  "vllm==0.32.0" \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --torch-backend=cu129
```

The requirements file covers the local inference stack, pipeline, data processing, Jupyter notebooks, publication figures, Parquet I/O, and reviewer-document generation. The explicit vLLM version and `cu129` backend prevent a GPU-less login node from silently selecting CPU-only PyTorch. A newer driver is backward-compatible with this stack: for example, an `nvidia-smi` result showing CUDA 13.2 can run binaries built for CUDA 12.9.

On a cluster, determine the driver supported by the **GPU compute nodes**, not the login node. Use your site's interactive GPU command or submit a short scheduler job that runs:

```bash
nvidia-smi
```

The `CUDA Version` shown by `nvidia-smi` is the newest CUDA runtime supported by the driver; installed applications may use an older compatible CUDA runtime. Do not use `--torch-backend=auto` from a login node where the NVIDIA driver is not visible, because it can install `torch+cpu`.

Verify the installed binaries on the login node without initializing a model:

```bash
python - <<'PY'
import torch
import vllm

print("torch:", torch.__version__)
print("torch CUDA build:", torch.version.cuda)
print("vLLM:", vllm.__version__)

assert torch.version.cuda == "12.9", "Expected the cu129 PyTorch build"
assert "+cpu" not in torch.__version__, "CPU-only PyTorch was installed"
PY
```

It is normal for `torch.cuda.is_available()` to be `False` on a GPU-less login node. It must become `True` inside the GPU job.

### If vLLM tries to build from source

If installation downloads `vllm-<version>.tar.gz` and then reports `AssertionError: CUDA_HOME is not set`, pip did not find a compatible prebuilt wheel. The missing `nvcc` is a consequence of that source-build fallback, not normally a RareMind prerequisite.

Check the platform and driver:

```bash
uname -m
ldd --version | head -n 1
nvidia-smi
python -m pip debug --verbose | sed -n '/Compatible tags/,+10p'
```

Recent official NVIDIA vLLM wheels require Linux on `x86_64` or `aarch64`, Python 3.11+, a supported NVIDIA GPU, and a sufficiently recent glibc. For example, the vLLM 0.20.2 wheel is tagged `manylinux_2_35`; on a host with glibc older than 2.35, an installer rejects that wheel and falls back to the source archive. Do not fix this by setting `CUDA_HOME` to a nonexistent directory.

Use one of these approaches instead:

1. Prefer the explicitly pinned `vllm==0.32.0`/`cu129` command above. Do not use backend auto-detection on a GPU-less login node.
2. On an older cluster OS, use a current vLLM Apptainer/Singularity or Docker image, or a newer compute node whose glibc satisfies the wheel tag.
3. Build from source only when the cluster provides a complete CUDA toolkit and compiler toolchain. In that case, load the cluster's CUDA module, verify `nvcc --version`, and set `CUDA_HOME` to the real toolkit directory before following vLLM's source-build instructions.

To make pip report an incompatible wheel immediately instead of silently starting a source build, use:

```bash
python -m pip install --only-binary=:all: vllm
```

If a previous installation selected CPU PyTorch or a mismatched CUDA 13 vLLM wheel and failed with `ImportError: libcudart.so.13: cannot open shared object file`, replace that stack:

```bash
uv pip uninstall vllm torch torchvision torchaudio

uv pip install -r requirements.txt \
  "vllm==0.32.0" \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --torch-backend=cu129
```

Do not run `vllm download-kernels` or instantiate `LLM` on a GPU-less login node: vLLM may report `Failed to infer device type`. Run kernel download and the final CUDA check inside the GPU job if needed.

Only the local PHI-deidentification workflow needs one additional model download:

```bash
python -m spacy download en_core_web_lg
```

Authenticate with Hugging Face if a configured model is gated:

```bash
hf auth login
```

Check the environment and configured resources before a long run:

```bash
python scripts/check_setup.py --config configs/default.yaml
```

---

## 📚 Required data and model resources

The large `data/` resources are intentionally not committed to Git.

### Download locally

```bash
python scripts/00_download_hpo.py
```

This downloads `data/hpo/hp.obo`.

### Request from the authors

The RareGraph and MONDO resources are distributed through a gated Hugging Face dataset. Request access from the authors using the dataset link they provide. Access is granted per Hugging Face account; after approval, authenticate with that same account:

```bash
hf auth login
```

From the RareMind repository root, set the approved dataset ID and download the five files. `--local-dir .` preserves their repository-relative paths, so no manual moving or renaming is needed:

```bash
RESOURCE_REPO="quannguyenminh103/RareGraph"

hf download "$RESOURCE_REPO" \
  data/knowledge_graph/RareGraph.json \
  data/knowledge_graph/raregraph_next_steps_normalized.json \
  data/mondo/hierarchy.json \
  data/mondo/omim_conversion.json \
  data/mondo/orphanet_conversion.json \
  --repo-type dataset \
  --local-dir .
```

The command creates the paths configured in `configs/default.yaml`:

```text
data/knowledge_graph/RareGraph.json                    # RareGraph
data/mondo/hierarchy.json                              # subtype → group mappings
data/mondo/omim_conversion.json                        # OMIM → MONDO
data/mondo/orphanet_conversion.json                    # Orphanet → MONDO
data/knowledge_graph/raregraph_next_steps_normalized.json
```

The normalized next-steps registry provides the most consistent Stage 10 action names and departments. If it is unavailable, Stage 10 uses a labeled lexical fallback. `complete_structured_mondo_kg.json` is optional/legacy and is not consumed by the current Stage 1–10 workflow.

Build the local BioLORD normalization caches after placing the resources:

```bash
python scripts/01_build_indexes.py --config configs/default.yaml
```

Qwen and BioLORD weights download from Hugging Face on first use unless already available in a shared cache.

### Patient and benchmark data

No patient records are distributed with the repository. CHOP and UDN data require authorization from the data-owning institution. Public benchmark cohorts must be obtained from their original sources and converted to the input structure below. Ground-truth label files are needed only for evaluation—not inference.

---

## 📥 Input format

The filename stem is the case identifier shared across modalities:

```text
inputs/
└── demo/
    ├── text/
    │   └── CASE_001.txt
    ├── free_hpo/
    │   └── CASE_001.txt          # optional HPO IDs or terms
    ├── image/
    │   └── CASE_001.png          # optional
    └── vcf/
        └── CASE_001.vcf          # optional
```

Clinical text is the usual starting point. Never send protected health information to an external provider unless explicitly approved under the applicable governance process; the default text and vision providers are local.

---

## 🚀 Run RareMind

### One patient

```bash
python scripts/run_pipeline.py \
  --config configs/default.yaml \
  --input_dir inputs \
  --dataset demo \
  --output_dir outputs \
  --case_id CASE_001 \
  --workflow all
```

### Entire dataset

```bash
python scripts/run_pipeline.py \
  --config configs/default.yaml \
  --input_dir inputs \
  --dataset demo \
  --output_dir outputs \
  --workflow all \
  --resume
```

`--resume` excludes cases already complete for the requested workflow and reconstructs missing prerequisites only where necessary.

### SLURM

Submit from the repository root after activating the environment:

```bash
mkdir -p logs

sbatch \
  --job-name=raremind-demo \
  --partition=gpuq \
  --gres=gpu:a100:1 \
  --cpus-per-gpu=1 \
  --mem=64G \
  --time=5-00:00:00 \
  --output=logs/raremind-demo-%j.out \
  --error=logs/raremind-demo-%j.err \
  --export=ALL \
  --wrap="bash scripts/run_agents.sh \
    --config configs/default.yaml \
    --input_dir inputs \
    --dataset demo \
    --output_dir outputs \
    --text_model Qwen/Qwen3-8B \
    --workflow all \
    --resume"
```

Without a SLURM array, one job processes the complete dataset. For five deterministic shards, add `--array=1-5` to `sbatch` and `--n_shards 5` to `run_agents.sh`.

### Workflow endpoints

| Command option | Runs through |
|---|---|
| `--workflow extract` | Stage 2: extracted and normalized patient evidence |
| `--workflow rank-original` | Stage 3: Original Rank |
| `--workflow case-signal` | Stage 3.5 only, reusing/recovering Stages 1–3 |
| `--workflow rank-final` | Stage 8: Final Rank |
| `--workflow all` | Stage 10: diagnoses, clinical report, tests, and specialties |

To complete missing Stage 9/10 reports from saved upstream results:

```bash
python scripts/run_pipeline.py \
  --config configs/default.yaml \
  --input_dir inputs --dataset demo --output_dir outputs \
  --workflow all --start-stage 9 --resume
```

Use `--workflow all --force-stages 9` when existing Stage 9/10 files must be overwritten.

---

## 📤 Key outputs

Each case is saved under `outputs/<dataset>/<case_id>/`.

```text
stage1_extraction.json              structured clinical extraction
stage2_patient_evidence.json        normalized patient evidence
stage3_group_ranking.tsv            Original disease-group ranking
stage8_final_group_ranking.tsv      Final disease-group ranking
stage9_reasoning_report.json        structured clinical synthesis
stage9_reasoning_report.txt         readable clinical report
stage9_reasoning_report.pdf         review-ready report
stage10_next_steps.tsv              investigations, specialties, and referrals
rank_trajectory.tsv                 auditable ranking transitions
```

Stage 9 explains the leading disease groups without changing their ranks. Stage 10 converts those hypotheses into normalized investigations and responsible specialties; it labels an action as a literal referral only when the underlying RareGraph evidence explicitly recommends referral or consultation.

---

## 📊 Evaluation

The CPU-only [disease-ranking evaluator](evaluation/README.md) calculates group-level Original or Final Rank performance using the fixed `directional_label_compatible` policy.

Quick final-rank evaluation:

```bash
bash evaluation/run_disease_ranking_evaluation.sh \
  --results-dir outputs/demo \
  --ground-truth /path/to/ground_truth.tsv \
  --hierarchy data/mondo/hierarchy.json \
  --kg data/knowledge_graph/RareGraph.json \
  --ranking final \
  --output-dir evaluation_results/demo_final
```

Use `--ranking original` to evaluate the Stage 3 ranking. Evaluation labels are used only by the evaluator and remain isolated from inference.

---

## 🧱 Repository map

```text
src/raremind/                  main RareMind implementation
configs/                       runtime configuration and prompts
scripts/                       pipeline, setup, and SLURM entry points
evaluation/                    disease-ranking evaluation
clinical_impact_analyses/      retrospective clinical-impact analyses
docs/                          detailed project and pipeline references
```

All pipeline imports use the `raremind` namespace. **RareGraph** refers to the knowledge graph, not a Python package.

---

## 🛡️ Intended use

RareMind is a research decision-support system. Its rankings and suggested actions are not medical advice or a substitute for clinical judgment. All outputs require review in the context of the complete patient record, prior testing, local practice, and test availability.

---

## 📚 Publication and citation

The full RareMind and RareGraph manuscripts are in preparation. Until they become available, please cite our [related publication](https://dl.acm.org/doi/abs/10.1007/978-3-032-30813-9_82).
