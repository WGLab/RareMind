#!/usr/bin/env python3
"""Validate a RareMind installation before launching a long cohort run."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pydantic": "pydantic",
    "yaml": "PyYAML",
    "requests": "requests",
    "orjson": "orjson",
    "obonet": "obonet",
    "networkx": "networkx",
    "rapidfuzz": "rapidfuzz",
    "PIL": "Pillow",
    "rich": "rich",
    "tqdm": "tqdm",
    "reportlab": "reportlab",
    "transformers": "transformers",
    "sentence_transformers": "sentence-transformers",
    "torch": "torch",
    "vllm": "vllm",
    "pyarrow": "pyarrow",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "json_repair": "json-repair",
    "IPython": "jupyterlab",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pypdf": "pypdf",
    "docx": "python-docx",
    "openpyxl": "openpyxl",
    "presidio_analyzer": "presidio-analyzer",
    "spacy": "spacy",
}

REQUIRED_PATH_KEYS = (
    "kg_path",
    "omim2path",
    "orphanet2path",
    "hierarchy",
    "hpo_obo",
)


def _resolve(repo_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else repo_root / path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check RareMind packages, configured resources, and GPU visibility."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_path = _resolve(repo_root, args.config)
    failures: list[str] = []
    warnings: list[str] = []

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        warnings.append("Python 3.11 is the tested version.")

    missing_packages = [
        package
        for module, package in REQUIRED_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing_packages:
        failures.append("Missing packages: " + ", ".join(missing_packages))
    else:
        print(f"Packages: OK ({len(REQUIRED_MODULES)} checked)")

    if not config_path.is_file():
        failures.append(f"Configuration file not found: {config_path}")
    elif importlib.util.find_spec("yaml") is not None:
        import yaml

        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        paths = config.get("paths", {})
        for key in REQUIRED_PATH_KEYS:
            value = paths.get(key)
            if not value:
                failures.append(f"Missing paths.{key} in {config_path}")
                continue
            resolved = _resolve(repo_root, value)
            if resolved.is_file():
                print(f"Resource {key}: OK ({resolved})")
            else:
                failures.append(f"Resource {key} not found: {resolved}")

        full_mondo_value = paths.get("full_mondo")
        if full_mondo_value:
            full_mondo = _resolve(repo_root, full_mondo_value)
            if full_mondo.is_file():
                print(f"Optional MONDO normalization source: OK ({full_mondo})")
            else:
                warnings.append(
                    "Optional full MONDO normalization source is absent; it is not "
                    "consumed by the current Stage 1-10 workflow: " + str(full_mondo)
                )

        registry_value = (config.get("next_steps", {}) or {}).get(
            "normalized_actions_path"
        )
        if registry_value:
            registry = _resolve(repo_root, registry_value)
            if registry.is_file():
                print(f"Optional Stage 10 registry: OK ({registry})")
            else:
                warnings.append(
                    "Optional Stage 10 normalized registry is absent; "
                    "RareMind will use its labeled lexical fallback: " + str(registry)
                )

    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            print(
                f"CUDA: OK ({torch.cuda.device_count()} device(s); "
                f"{torch.cuda.get_device_name(0)})"
            )
        else:
            warnings.append(
                "PyTorch cannot see an NVIDIA GPU. CPU-only inspection is possible, "
                "but local vLLM pipeline stages require a supported GPU."
            )

    for message in warnings:
        print(f"WARNING: {message}")
    for message in failures:
        print(f"ERROR: {message}")

    if failures:
        print(f"Setup check failed with {len(failures)} error(s).")
        return 1
    print("Setup check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
