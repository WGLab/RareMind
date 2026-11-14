#!/usr/bin/env python3
"""Evaluate RareMind disease-group rankings against MONDO ground truth.

This is a CPU-only post-processing command. It never launches RareMind, edits
pipeline outputs, or uses ground truth during inference.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


RANKING_FILES = {
    "original": "stage3_group_ranking.tsv",
    "final": "stage8_final_group_ranking.tsv",
}
RANK_COLUMNS = {
    "original": ("group_rank", "rank"),
    "final": ("group_rank", "rank", "adjusted_rank", "final_rank"),
}
IGNORED_DIRECTIONAL_TOKENS = {
    "the", "a", "an", "of", "and", "or", "with", "without", "due",
    "to", "rare", "unspecified",
}


def parse_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    if text[:1] in "[({" and text[-1:] in "])}":
        for loader in (json.loads, ast.literal_eval):
            try:
                loaded = loader(text)
                if isinstance(loaded, (list, tuple, set)):
                    return [str(item).strip() for item in loaded if str(item).strip()]
            except Exception:
                pass
    return [item.strip() for item in re.split(r"[|;,]", text) if item.strip()]


def normalize_mondo_id(value: Any) -> str | None:
    text = str(value or "").strip().upper().replace("MONDO_", "MONDO:")
    match = re.search(r"MONDO:\d+", text)
    return match.group(0) if match else None


def normalize_ranked_id(value: Any) -> str:
    mondo = normalize_mondo_id(value)
    return mondo or str(value or "").strip().upper()


def _first_present(record: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in record and str(record[name]).strip() not in {"", "nan", "None"}:
            return record[name]
    return None


def load_ground_truth(path: Path) -> pd.DataFrame:
    """Load JSON, TSV, or CSV truth with one row/record per output case."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            iterator = payload.items()
        elif isinstance(payload, list):
            iterator = enumerate(payload)
        else:
            raise TypeError("Ground-truth JSON must be an object or list")
        for key, value in iterator:
            record = dict(value) if isinstance(value, dict) else {"mondo_id": value}
            record.setdefault("case_id", key)
            records.append(record)
    else:
        sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        records = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False).to_dict("records")

    rows = []
    for record in records:
        case_id = _first_present(
            record, ("case_id", "sample_id", "patient_id", "MRN", "mrn")
        )
        if case_id is None:
            raise ValueError(
                "Every truth record needs case_id (aliases: sample_id, patient_id, MRN)"
            )
        raw_truth: list[Any] = []
        for column in (
            "mondo_id", "mondo_ids", "mondo", "true_mondo_id",
            "true_mondo_ids", "ANCHOR_mondo",
        ):
            if column in record:
                raw_truth.extend(parse_list(record[column]))
        truth_ids = sorted({mid for item in raw_truth if (mid := normalize_mondo_id(item))})
        if not truth_ids:
            raise ValueError(f"{case_id}: no valid MONDO ground-truth ID")
        diagnosis = _first_present(
            record, ("diagnosis", "Diagnosis", "disease_name", "true_diagnosis")
        )
        rows.append({
            "case_id": str(case_id).strip(),
            "diagnosis": str(diagnosis or "").strip(),
            "true_mondo_ids": truth_ids,
        })
    truth = pd.DataFrame(rows)
    if truth["case_id"].duplicated().any():
        duplicates = truth.loc[truth["case_id"].duplicated(False), "case_id"].tolist()
        raise ValueError(f"Duplicate ground-truth case IDs: {duplicates[:10]}")
    return truth.sort_values("case_id", kind="stable").reset_index(drop=True)


def load_hierarchy(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError("hierarchy.json must be an object keyed by MONDO ID")
    return payload


def group_ids(disease_id: str, hierarchy: dict[str, Any]) -> list[str]:
    did = normalize_ranked_id(disease_id)
    record = hierarchy.get(did, {}) if isinstance(hierarchy.get(did, {}), dict) else {}
    values = parse_list(record.get("group_ids"))
    if not values and record.get("group_id"):
        values = [record["group_id"]]
    normalized = [normalize_ranked_id(value) for value in values if str(value).strip()]
    return list(dict.fromkeys(normalized or [did]))


def normalize_alias(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold())
    return re.sub(r"\s+", " ", text).strip()


def directional_tokens(value: str) -> set[str]:
    return {
        token for token in normalize_alias(value).split()
        if token not in IGNORED_DIRECTIONAL_TOKENS
    }


def has_directional_contradiction(truth_alias: str, candidate_alias: str) -> bool:
    truth = normalize_alias(truth_alias)
    candidate = normalize_alias(candidate_alias)
    tt, ct = set(truth.split()), set(candidate.split())

    def nonsyndromic(text: str, tokens: set[str]) -> bool:
        return "nonsyndromic" in tokens or bool(re.search(r"\bnon\s+syndromic\b", text))

    truth_non, candidate_non = nonsyndromic(truth, tt), nonsyndromic(candidate, ct)
    if ("syndromic" in tt or truth_non) and ("syndromic" in ct or candidate_non):
        if truth_non != candidate_non:
            return True
    for left, right in (
        ("deletion", "duplication"), ("gain", "loss"),
        ("hypomorphic", "hypermorphic"), ("hypoactive", "hyperactive"),
        ("deficiency", "excess"), ("dominant", "recessive"),
    ):
        if (left in tt and right in ct) or (right in tt and left in ct):
            return True
    inheritance = {"dominant", "recessive", "x linked", "y linked", "mitochondrial"}
    ti = {item for item in inheritance if item in truth}
    ci = {item for item in inheritance if item in candidate}
    if ti and ci and ti.isdisjoint(ci):
        return True
    locus_pattern = r"\b\d+[pq]\d+(?:\s+\d+)*\b"
    truth_loci = set(re.findall(locus_pattern, truth))
    candidate_loci = set(re.findall(locus_pattern, candidate))
    return bool(truth_loci and candidate_loci and truth_loci.isdisjoint(candidate_loci))


def directional_alias_compatible(truth_alias: str, candidate_alias: str) -> bool:
    truth_tokens = directional_tokens(truth_alias)
    candidate_tokens = directional_tokens(candidate_alias)
    return (
        len(truth_tokens) >= 2
        and truth_tokens.issubset(candidate_tokens)
        and not has_directional_contradiction(truth_alias, candidate_alias)
    )


def requires_identity_protection(value: str) -> bool:
    """Keep explicit contradiction-bearing diagnoses out of lossy groups."""
    normalized = normalize_alias(value)
    tokens = set(normalized.split())
    nonsyndromic = "nonsyndromic" in tokens or bool(
        re.search(r"\bnon\s+syndromic\b", normalized)
    )
    polarity = {
        "deletion", "duplication", "gain", "loss", "deficiency", "excess",
        "hypomorphic", "hypermorphic", "hypoactive", "hyperactive",
        "dominant", "recessive",
    }
    return nonsyndromic or bool(tokens & polarity)


def load_aliases(kg_path: Path, hierarchy: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    payload = json.loads(Path(kg_path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError("RareGraph JSON must be an object keyed by disease ID")
    aliases: dict[str, set[str]] = {}
    alias_to_ids: dict[str, set[str]] = defaultdict(set)
    token_to_ids: dict[str, set[str]] = defaultdict(set)
    all_ids = set(payload) | set(hierarchy)
    for raw_id in all_ids:
        did = normalize_ranked_id(raw_id)
        entry = payload.get(raw_id, {}) if isinstance(payload.get(raw_id, {}), dict) else {}
        meta = entry.get("meta", {}) if isinstance(entry.get("meta"), dict) else {}
        hierarchy_record = hierarchy.get(did, {}) if isinstance(hierarchy.get(did, {}), dict) else {}
        values: list[Any] = [
            entry.get("preferred_title"), entry.get("name"), entry.get("label"),
            meta.get("preferred_title"), meta.get("name"), meta.get("label"),
            hierarchy_record.get("name"),
        ]
        for block in (
            entry.get("aliases"), entry.get("synonyms"), entry.get("alternative_titles"),
            meta.get("aliases"), meta.get("synonyms"),
        ):
            values.extend(parse_list(block))
        normalized = {
            alias for value in values if value and (alias := normalize_alias(value))
            and len(alias) >= 6 and alias not in {"unknown disease", "not otherwise specified"}
        }
        aliases[did] = normalized
        for alias in normalized:
            alias_to_ids[alias].add(did)
            for token in directional_tokens(alias):
                token_to_ids[token].add(did)
    # Highly ambiguous aliases are unsafe identity evidence.
    alias_to_ids = {alias: ids for alias, ids in alias_to_ids.items() if len(ids) <= 8}
    return aliases, alias_to_ids, dict(token_to_ids)


class TruthMatcher:
    def __init__(self, hierarchy_path: Path, kg_path: Path):
        self.hierarchy = load_hierarchy(hierarchy_path)
        self.aliases, self.alias_to_ids, self.token_to_ids = load_aliases(
            kg_path, self.hierarchy
        )
        self.identity_protected_ids = {
            did for did, aliases in self.aliases.items()
            if any(requires_identity_protection(alias) for alias in aliases)
        }

    def groups(self, disease_id: str) -> list[str]:
        did = normalize_ranked_id(disease_id)
        if did in self.identity_protected_ids:
            return [did]
        return group_ids(did, self.hierarchy)

    def targets(self, truth_ids: list[str]) -> dict[str, tuple[int, str]]:
        targets: dict[str, tuple[int, str]] = {}

        def add(group_id: str, priority: int, method: str) -> None:
            current = targets.get(group_id)
            if current is None or priority < current[0]:
                targets[group_id] = (priority, method)

        for truth_id in truth_ids:
            for gid in self.groups(truth_id):
                add(gid, 0, "exact_hierarchy_group")
        equivalent = set(truth_ids)
        truth_aliases = {alias for did in truth_ids for alias in self.aliases.get(did, set())}
        for alias in truth_aliases:
            equivalent.update(self.alias_to_ids.get(alias, set()))
        for did in equivalent:
            method = "canonical_identity" if did in truth_ids else "authoritative_synonym"
            for gid in self.groups(did):
                add(gid, 1, method)

        directional_ids: set[str] = set()
        for truth_alias in truth_aliases:
            tokens = directional_tokens(truth_alias)
            candidate_sets = [self.token_to_ids.get(token, set()) for token in tokens]
            candidates = (
                set.intersection(*candidate_sets)
                if candidate_sets and all(candidate_sets) else set()
            )
            for did in candidates:
                if any(
                    directional_alias_compatible(truth_alias, candidate_alias)
                    for candidate_alias in self.aliases.get(did, set())
                ):
                    directional_ids.add(did)
        for did in directional_ids:
            for gid in self.groups(did):
                add(gid, 2, "directional_specific_candidate")
        return targets

    def best_match(self, ranks: dict[str, float], truth_ids: list[str]) -> tuple[float, str, str | None, int]:
        targets = self.targets(truth_ids)
        matches = [
            (float(ranks[gid]), priority, method, gid)
            for gid, (priority, method) in targets.items() if gid in ranks
        ]
        if not matches:
            return np.nan, "no_match", None, len(targets)
        rank, _priority, method, gid = min(matches, key=lambda item: (item[0], item[1], item[3]))
        return rank, method, gid, len(targets)


def read_ranking(path: Path, ranking: str) -> tuple[dict[str, float], str]:
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if frame.empty:
        return {}, "empty_ranking"
    if "group_id" not in frame:
        raise ValueError("ranking lacks scalar group_id")
    rank_col = next((column for column in RANK_COLUMNS[ranking] if column in frame), None)
    if rank_col is None:
        raise ValueError(f"ranking lacks one of {RANK_COLUMNS[ranking]}")
    ids = frame["group_id"].map(normalize_ranked_id)
    ranks = pd.to_numeric(frame[rank_col], errors="coerce")
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("group_id values must be nonblank and unique")
    if ranks.isna().any() or ranks.le(0).any():
        raise ValueError("group ranks must be positive numbers")
    return dict(zip(ids, ranks.astype(float))), rank_col


def discover_ranking_paths(results_dir: Path, filename: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in Path(results_dir).rglob(filename):
        case_id = path.parent.name
        if case_id in paths:
            raise ValueError(f"Duplicate {filename} for case {case_id}: {paths[case_id]} and {path}")
        paths[case_id] = path
    return paths


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = load_ground_truth(args.ground_truth)
    rank_filename = RANKING_FILES[args.ranking]
    ranking_paths = discover_ranking_paths(args.results_dir, rank_filename)
    matcher = TruthMatcher(args.hierarchy, args.kg)
    rows = []
    for record in truth.to_dict("records"):
        case_id = record["case_id"]
        path = ranking_paths.get(case_id)
        row = {
            **record,
            "ranking": args.ranking,
            "matching_policy": "directional_label_compatible",
            "ranking_path": str(path) if path else "",
            "ranking_file_found": path is not None,
            "ranking_valid": False,
            "n_ranked_groups": 0,
            "truth_rank": np.nan,
            "match_method": "missing_ranking_file" if path is None else "no_match",
            "matched_group_id": None,
            "n_compatible_truth_groups": 0,
            "error": "",
        }
        if path is not None:
            try:
                ranks, rank_column = read_ranking(path, args.ranking)
                rank, method, matched_group, n_targets = matcher.best_match(
                    ranks, record["true_mondo_ids"]
                )
                row.update({
                    "ranking_valid": bool(ranks),
                    "n_ranked_groups": len(ranks),
                    "rank_column": rank_column,
                    "truth_rank": rank,
                    "match_method": method,
                    "matched_group_id": matched_group,
                    "n_compatible_truth_groups": n_targets,
                })
            except Exception as exc:
                row.update({
                    "match_method": "ranking_error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        rows.append(row)
    audit = pd.DataFrame(rows)
    denominator = len(audit)
    matched = pd.to_numeric(audit["truth_rank"], errors="coerce")
    summary_rows = [
        ("ranking", args.ranking),
        ("matching_policy", "directional_label_compatible"),
        ("ranking_filename", rank_filename),
        ("n_ground_truth_cases", denominator),
        ("n_ranking_files_found", int(audit["ranking_file_found"].sum())),
        ("n_valid_rankings", int(audit["ranking_valid"].sum())),
        ("n_truth_rank_resolved", int(matched.notna().sum())),
        ("truth_rank_resolution_rate", float(matched.notna().mean()) if denominator else np.nan),
        ("mean_reciprocal_rank", float((1.0 / matched).fillna(0.0).mean()) if denominator else np.nan),
        ("median_truth_rank_among_resolved", float(matched.median()) if matched.notna().any() else np.nan),
        ("n_ranking_errors", int(audit["error"].astype(bool).sum())),
    ]
    for k in args.top_k:
        hits = int(matched.le(k).fillna(False).sum())
        summary_rows.extend([
            (f"top_{k}_n", hits),
            (f"top_{k}_rate", hits / denominator if denominator else np.nan),
        ])
        audit[f"truth_top_{k}"] = matched.le(k).fillna(False)
    summary = pd.DataFrame(summary_rows, columns=["metric", "value"])
    return audit, summary


def parse_top_k(value: str) -> list[int]:
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("--top-k must contain positive integers")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--hierarchy", type=Path, required=True)
    parser.add_argument("--kg", type=Path, required=True, help="RareGraph JSON used for names/synonyms")
    parser.add_argument("--ranking", choices=tuple(RANKING_FILES), default="final")
    parser.add_argument("--top-k", type=parse_top_k, default=parse_top_k("1,3,5,10,30"))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for path in (args.results_dir, args.ground_truth, args.hierarchy, args.kg):
        if not path.exists():
            raise FileNotFoundError(path)
    audit, summary = evaluate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "disease_ranking_per_case.tsv"
    summary_path = args.output_dir / "disease_ranking_summary.tsv"
    config_path = args.output_dir / "evaluation_config.json"
    audit.to_csv(audit_path, sep="\t", index=False)
    summary.to_csv(summary_path, sep="\t", index=False)
    config_path.write_text(json.dumps({
        "results_dir": str(args.results_dir.resolve()),
        "ground_truth": str(args.ground_truth.resolve()),
        "hierarchy": str(args.hierarchy.resolve()),
        "kg": str(args.kg.resolve()),
        "ranking": args.ranking,
        "top_k": args.top_k,
        "ranking_filename": RANKING_FILES[args.ranking],
        "denominator_policy": "all_ground_truth_cases",
        "matching_policy": "directional_label_compatible",
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {audit_path}")
    print(f"Saved: {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
