"""Canonical one-to-many disease-to-group membership helpers.

Subtype ranking tables remain one row per disease and store ordered JSON arrays
in ``group_ids``/``group_names``. Group-specific processing explicitly explodes
those memberships into one row per ``(disease_id, group_id)``.
"""
from __future__ import annotations

import ast
import json
from typing import Any, Iterable

import pandas as pd


def parse_group_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except (TypeError, ValueError):
            pass
        text = str(value).strip()
        if not text or text.casefold() in {"nan", "none", "<na>"}:
            return []
        raw = None
        if text.startswith("["):
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(text)
                    if isinstance(parsed, (list, tuple, set)):
                        raw = list(parsed)
                        break
                except Exception:
                    pass
        if raw is None:
            raw = [text]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = str(item or "").strip()
        if text and text.casefold() not in {"nan", "none", "<na>"} and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def hierarchy_memberships(
    disease_id: str,
    disease_name: str,
    record: Any,
) -> list[tuple[str, str]]:
    """Normalize new plural and legacy singular hierarchy records."""
    did = str(disease_id or "").strip()
    dname = str(disease_name or did).strip() or did
    record = record if isinstance(record, dict) else {}
    ids = parse_group_list(record.get("group_ids"))
    names = parse_group_list(record.get("group_names"))
    if not ids:
        legacy_id = str(record.get("group_id") or did).strip() or did
        legacy_name = str(
            record.get("group_name") or record.get("name") or dname
        ).strip() or dname
        ids, names = [legacy_id], [legacy_name]
    if len(ids) != len(names):
        raise ValueError(
            f"Hierarchy record {did} has {len(ids)} group_ids but "
            f"{len(names)} group_names"
        )
    memberships: list[tuple[str, str]] = []
    seen: set[str] = set()
    for gid, gname in zip(ids, names):
        gid = str(gid or "").strip()
        gname = str(gname or "").strip()
        if not gid:
            raise ValueError(f"Hierarchy record {did} contains a blank group ID")
        if gid in seen:
            continue
        seen.add(gid)
        memberships.append((gid, gname or (dname if gid == did else gid)))
    return memberships or [(did, dname)]


def memberships_for_disease(kg_index: Any, disease_id: str) -> list[tuple[str, str]]:
    did = str(disease_id or "").strip()
    disease_name = str(getattr(kg_index, "disease_name", {}).get(did, did))
    ids = parse_group_list(getattr(kg_index, "disease_groups", {}).get(did))
    names = parse_group_list(getattr(kg_index, "disease_group_names", {}).get(did))
    if not ids:
        legacy = str(getattr(kg_index, "disease_group", {}).get(did, "") or "").strip()
        ids = [legacy or did]
    if len(names) != len(ids):
        names = [str(getattr(kg_index, "disease_name", {}).get(gid, gid)) for gid in ids]
    return [(gid, name or (disease_name if gid == did else gid)) for gid, name in zip(ids, names)]


def attach_group_lists(frame: pd.DataFrame, kg_index: Any) -> pd.DataFrame:
    """Return one row per subtype with ordered JSON-array membership columns."""
    if frame is None or frame.empty or "disease_id" not in frame:
        return frame
    out = frame.copy()
    memberships = [memberships_for_disease(kg_index, did) for did in out["disease_id"]]
    out["group_ids"] = [json.dumps([gid for gid, _ in values]) for values in memberships]
    out["group_names"] = [json.dumps([name for _, name in values]) for values in memberships]
    out["n_groups"] = [len(values) for values in memberships]
    # Singular columns incorrectly imply a primary group. They are reserved for
    # exploded/aggregated group artifacts only.
    out = out.drop(columns=["group_id", "group_name", "mondo_group_id"], errors="ignore")
    return out


def explode_group_memberships(frame: pd.DataFrame, kg_index: Any | None = None) -> pd.DataFrame:
    """Expand subtype rows to unique ``(disease_id, group_id)`` memberships."""
    if frame is None or frame.empty or "disease_id" not in frame:
        return pd.DataFrame() if frame is None else frame.copy()
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict("records"):
        did = str(record.get("disease_id") or "").strip()
        ids = parse_group_list(record.get("group_ids"))
        names = parse_group_list(record.get("group_names"))
        if not ids and record.get("group_id"):
            ids = parse_group_list(record.get("group_id"))
            names = parse_group_list(record.get("group_name"))
        if not ids and kg_index is not None:
            memberships = memberships_for_disease(kg_index, did)
        else:
            if len(names) != len(ids):
                names = [
                    str(getattr(kg_index, "disease_name", {}).get(gid, gid))
                    if kg_index is not None else gid
                    for gid in ids
                ]
            memberships = list(zip(ids, names))
        if not memberships:
            memberships = [(did, str(record.get("disease_name") or did))]
        seen: set[str] = set()
        for gid, gname in memberships:
            gid = str(gid or "").strip()
            if not gid or gid in seen:
                continue
            seen.add(gid)
            row = dict(record)
            row["group_id"] = gid
            row["group_name"] = str(gname or gid).strip() or gid
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=list(frame.columns) + ["group_id", "group_name"])
    expanded = pd.DataFrame(rows)
    context_columns = [
        column for column in ("patient_id", "MRN", "case_id", "sample_name")
        if column in expanded.columns
    ]
    return expanded.drop_duplicates(
        context_columns + ["disease_id", "group_id"], keep="first"
    )


def group_ids_for_row(row: Any, kg_index: Any | None = None) -> list[str]:
    getter = row.get if hasattr(row, "get") else lambda key, default=None: getattr(row, key, default)
    ids = parse_group_list(getter("group_ids", None))
    if ids:
        return ids
    scalar = str(getter("group_id", "") or getter("mondo_group_id", "") or "").strip()
    if scalar:
        return [scalar]
    did = str(getter("disease_id", "") or "").strip()
    if kg_index is not None:
        return [gid for gid, _ in memberships_for_disease(kg_index, did)]
    return [did] if did else []
