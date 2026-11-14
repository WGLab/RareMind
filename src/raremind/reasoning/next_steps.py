"""Stage 10: normalized investigations and specialist referrals.

The final Top-10 disease groups are the ranking units. Every subtype within a
selected group may contribute RareGraph actions, but a canonical action gets
that group's reciprocal-rank weight at most once. This retains subtype detail
without rewarding groups merely because they contain more subtypes.
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from raremind.kg.grouping import explode_group_memberships

logger = logging.getLogger(__name__)

ACTION_REPLACEMENTS = (
    (r"\b6[ -]?minute walk(?:ing)? test\b", "six minute walk test"),
    (r"\b6mwt\b", "six minute walk test"),
    (r"\becho(?:cardiography)?\b", "echocardiogram"),
    (r"\bb[- ]?type natriuretic peptide\b", "bnp"),
    (r"\bbrain natriuretic peptide\b", "bnp"),
    (r"\bmagnetic resonance imaging\b", "mri"),
    (r"\bcomputed tomography\b", "ct"),
    (r"\bwhole[- ]exome sequencing\b", "whole exome sequencing"),
    (r"\bwhole[- ]genome sequencing\b", "whole genome sequencing"),
)

RAW_EVIDENCE_COLUMNS = [
    "group_id", "group_name", "group_final_rank", "rank_weight",
    "disease_id", "disease_name", "subtype_final_rank", "node_id",
    "canonical_test", "department", "raw_source", "action_norm", "field",
    "normalization_source",
]
RECOMMENDATION_COLUMNS = [
    "output_type", "action_rank", "action", "action_norm", "department", "departments",
    "recommendation_basis", "explanation",
    "total_weight", "support_groups", "best_supporting_group_rank",
    "candidate_ranks", "action_aliases", "fields", "supporting_group_ids",
    "supporting_group_names", "supporting_disease_ids", "supporting_disease_names",
]

# The internal recommendation frame above retains provenance needed for
# weighting and Stage 9 synthesis. The persisted Stage 10 artifact is a concise
# clinician-facing table and intentionally omits subtype and run metadata.
STAGE10_TABLE_COLUMNS = [
    "case_id", "status", "output_type", "action_rank", "action",
    "departments", "explanation",
]


def stage10_output_table(
    recommendations: pd.DataFrame,
    *,
    case_id: str,
    status: str = "complete",
) -> pd.DataFrame:
    """Return the stable, simplified Stage 10 TSV schema."""
    if recommendations is None or recommendations.empty:
        return pd.DataFrame([{
            "case_id": case_id,
            "status": status,
            "output_type": pd.NA,
            "action_rank": pd.NA,
            "action": pd.NA,
            "departments": pd.NA,
            "explanation": pd.NA,
        }], columns=STAGE10_TABLE_COLUMNS)
    table = recommendations.copy()
    table.insert(0, "status", status)
    table.insert(0, "case_id", case_id)
    for column in STAGE10_TABLE_COLUMNS:
        if column not in table:
            table[column] = pd.NA
    return table[STAGE10_TABLE_COLUMNS]

VALID_DEPARTMENTS = (
    "General Pediatrics", "Internal Medicine", "Complex Care",
    "Medical Genetics", "Genetic Counseling", "Metabolism", "Neurology",
    "Cardiology", "Hematology", "Oncology", "Endocrinology",
    "Gastroenterology", "Hepatology", "Pulmonology", "Nephrology",
    "Urology", "Rheumatology", "Immunology", "Infectious Diseases",
    "Dermatology", "Developmental-Behavioral Pediatrics", "Neonatology",
    "General Surgery", "Neurosurgery", "Orthopedics",
    "Ophthalmology", "Otolaryngology", "Psychiatry", "Audiology",
    "Laboratory Medicine", "Diagnostic Imaging", "Speech-Language Pathology",
    "Occupational Therapy", "Nutrition",
)

DEPARTMENT_ALIASES = {
    "Orthopedic Surgery": "Orthopedics",
    "Radiology": "Diagnostic Imaging",
    "Surgery": "General Surgery",
    "Developmental Pediatrics": "Developmental-Behavioral Pediatrics",
    "Primary Care": "General Pediatrics",
    "Laboratory": "Laboratory Medicine",
}


def _valid_departments(value: Any) -> list[str]:
    values = value if isinstance(value, (list, tuple, set)) else [value]
    result: list[str] = []
    for item in values:
        department = DEPARTMENT_ALIASES.get(str(item or "").strip(), str(item or "").strip())
        if department in VALID_DEPARTMENTS and department not in result:
            result.append(department)
    return result


def canonical_action(text: Any) -> str:
    value = str(text or "").lower().strip().replace("&", " and ")
    for pattern, replacement in ACTION_REPLACEMENTS:
        value = re.sub(pattern, replacement, value)
    value = re.sub(r"[^a-z0-9+/-]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _fallback_department(action: str, field: str) -> str | None:
    """Conservative fallback; production departments come from the LLM registry."""
    value = canonical_action(action)
    rules = (
        ("Occupational Therapy", r"\b(occupational therapy|ot consult)\b"),
        ("Speech-Language Pathology", r"\b(speech therapy|speech-language|slp)\b"),
        ("Nutrition", r"\b(dietitian|nutrition|feeding evaluation)\b"),
        ("Otolaryngology", r"\b(nasal cautery|otolaryng|ent\b)"),
        ("Orthopedics", r"\b(orthopedic|orthopaedic)\b"),
        ("Medical Genetics", r"\b(exome|genome|gene|genetic|microarray|sequenc|methylation)\b"),
        ("Cardiology", r"\b(echo|echocardi|ecg|ekg|electrocardiogram|cardiac|heart|holter)\b"),
        ("Diagnostic Imaging", r"\b(mri|ct|radiograph|ultrasound|imaging)\b"),
        ("Neurology", r"\b(eeg|neurolog|seizure)\b"),
        ("Ophthalmology", r"\b(ophthalm|eye exam|retina|vision)\b"),
        ("Audiology", r"\b(audiolog|hearing)\b"),
        ("Pulmonology", r"\b(pulmonary|spirometry|sleep study|polysomn)\b"),
        ("Metabolism", r"\b(amino acid|organic acid|acylcarnitine|metabolic)\b"),
        ("Laboratory Medicine", r"\b(assay|blood|serum|plasma|urine|laboratory|biomarker|level|panel)\b"),
    )
    for department, pattern in rules:
        if re.search(pattern, value):
            return department
    return None


def extract_action_names(
    node: Any,
    fields: Iterable[str],
    normalized_steps: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract original actions, using the registry only as an attached mapping.

    RareGraph remains authoritative: a registry row cannot introduce an action
    unless its ``raw_source`` matches an action actually present in this node.
    Every unmatched original action is retained through lexical fallback.
    """
    records: list[dict[str, Any]] = []
    if not isinstance(node, dict):
        return []
    meta = node.get("meta", {}) if isinstance(node.get("meta"), dict) else {}
    originals: list[tuple[str, str]] = []
    for field in fields:
        block = node.get(field, meta.get(field))
        if isinstance(block, dict):
            names = list(block)
        elif isinstance(block, list):
            names = [
                item.get("name") or item.get("test") or item.get("evaluation")
                if isinstance(item, dict) else item for item in block
            ]
        elif isinstance(block, str):
            names = [x for x in re.split(r"[\n;•]+", block) if x.strip()]
        else:
            names = []
        for name in names:
            if name and canonical_action(name):
                originals.append((str(name).strip(), str(field)))

    attached = normalized_steps
    if attached is None and isinstance(node.get("next_steps_normalized"), list):
        attached = node.get("next_steps_normalized")
    normalized_by_source: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in attached or []:
        if not isinstance(item, dict):
            continue
        source_key = canonical_action(item.get("raw_source"))
        if source_key:
            normalized_by_source[source_key].append(item)

    for raw_source, field in originals:
        matches = normalized_by_source.get(canonical_action(raw_source), [])
        added = False
        for item in matches:
            test = item.get("canonical_test") or item.get("test")
            if not test or not canonical_action(test):
                continue
            departments = _valid_departments(
                item.get("departments", item.get("department"))
            )
            for department in departments or [None]:
                records.append({
                    "canonical_test": str(test).strip(),
                    "department": department,
                    "raw_source": raw_source,
                    "field": field,
                    "normalization_source": "llm_registry",
                })
            added = True
        if not added:
            records.append({
                "canonical_test": raw_source,
                "department": _fallback_department(raw_source, field),
                "raw_source": raw_source,
                "field": field,
                "normalization_source": "lexical_fallback",
            })
    return records


def collapse_to_top_groups(final_df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Collapse the complete subtype ranking before selecting Top-K groups."""
    if final_df is None or final_df.empty:
        return pd.DataFrame()
    if "disease_id" not in final_df:
        raise ValueError("Stage 10 requires disease_id")
    frame = explode_group_memberships(final_df)
    rank_col = next((c for c in (
        "final_rank", "reconciled_rank", "reranked_rank_subtype", "adjusted_rank", "rank"
    ) if c in frame), None)
    if rank_col is None:
        raise ValueError("Stage 10 could not find a final rank column")
    frame["_subtype_final_rank"] = pd.to_numeric(frame[rank_col], errors="coerce")
    frame = frame[frame["_subtype_final_rank"].notna()].copy()
    if "group_id" not in frame:
        frame["group_id"] = frame["disease_id"]
    frame["group_id"] = frame["group_id"].astype("string").fillna("").str.strip()
    blank = frame["group_id"].eq("")
    frame.loc[blank, "group_id"] = frame.loc[blank, "disease_id"].astype(str)
    fallback_names = frame.get("disease_name", frame["disease_id"]).astype("string")
    if "group_name" not in frame:
        frame["group_name"] = fallback_names
    frame["group_name"] = frame["group_name"].astype("string").fillna("").str.strip()
    blank = frame["group_name"].eq("")
    frame.loc[blank, "group_name"] = fallback_names.loc[blank]
    groups = (
        frame.sort_values(["_subtype_final_rank", "disease_id"], kind="stable")
        .drop_duplicates("group_id", keep="first").head(int(top_k)).copy()
    )
    groups["group_final_rank"] = np.arange(1, len(groups) + 1)
    groups["final_rank"] = groups["group_final_rank"]
    groups["representative_disease_id"] = groups["disease_id"]
    groups["representative_disease_name"] = groups.get("disease_name", groups["disease_id"])
    return groups.reset_index(drop=True)


def collect_group_actions(
    groups: pd.DataFrame,
    kg: dict[str, dict[str, Any]],
    fields: Iterable[str],
    *,
    all_candidates: pd.DataFrame | None = None,
    normalized_actions: dict[str, list[dict[str, Any]]] | None = None,
    subtype_rank_cutoff: int = 30,
) -> pd.DataFrame:
    """Collect Top-N subtype actions, counting each canonical action once/group.

    The selected group node itself is always considered because it is one of
    the final Top-K group candidates. Subtype nodes contribute only when their
    numeric Final Rank is within ``subtype_rank_cutoff``.
    """
    if groups is None or groups.empty:
        return pd.DataFrame(columns=RAW_EVIDENCE_COLUMNS)
    normalized_actions = normalized_actions or {}
    candidates = explode_group_memberships(
        all_candidates.copy() if all_candidates is not None else groups.copy()
    )
    if "group_id" not in candidates:
        candidates["group_id"] = candidates["disease_id"]
    candidates["group_id"] = candidates["group_id"].astype("string").fillna("")
    blank_group = candidates["group_id"].str.strip().eq("")
    candidates.loc[blank_group, "group_id"] = candidates.loc[
        blank_group, "disease_id"
    ].astype(str)
    rank_col = next((c for c in (
        "final_rank", "reconciled_rank", "reranked_rank_subtype", "adjusted_rank", "rank"
    ) if c in candidates), None)
    rows: list[dict[str, Any]] = []
    for group in groups.to_dict("records"):
        gid = str(group.get("group_id") or group.get("disease_id") or "").strip()
        group_rank = int(group.get("group_final_rank") or group.get("final_rank"))
        members = candidates[candidates["group_id"].astype(str).eq(gid)]
        if rank_col:
            member_ranks = pd.to_numeric(members[rank_col], errors="coerce")
            members = members[
                member_ranks.notna() & member_ranks.le(int(subtype_rank_cutoff))
            ]
        if members.empty:
            members = pd.DataFrame([group])
        member_records = members.to_dict("records") + [{
            "disease_id": gid, "disease_name": group.get("group_name") or gid,
        }]
        seen: set[tuple[str, str]] = set()
        for member in member_records:
            did = str(member.get("disease_id") or "").strip()
            if not did:
                continue
            for action in extract_action_names(kg.get(did, {}), fields, normalized_actions.get(did)):
                key = canonical_action(action["canonical_test"])
                relationship = (key, str(action.get("department") or ""))
                if not key or relationship in seen:
                    continue
                seen.add(relationship)
                rows.append({
                    "group_id": gid,
                    "group_name": str(group.get("group_name") or gid),
                    "group_final_rank": group_rank,
                    "rank_weight": 1.0 / group_rank,
                    "disease_id": did,
                    "disease_name": str(member.get("disease_name") or did),
                    "subtype_final_rank": pd.to_numeric(member.get(rank_col), errors="coerce") if rank_col else np.nan,
                    "node_id": did,
                    "canonical_test": action["canonical_test"],
                    "department": action.get("department"),
                    "raw_source": action.get("raw_source"),
                    "action_norm": key,
                    "field": action.get("field"),
                    "normalization_source": action.get("normalization_source"),
                })
    return pd.DataFrame(rows, columns=RAW_EVIDENCE_COLUMNS)


def _semantic_clusters(labels: Sequence[str], embedder: Any | None, threshold: float):
    labels = list(labels)
    if not labels:
        return [], "lexical"
    if embedder is None or len(labels) == 1:
        return [[x] for x in labels], "lexical"
    try:
        matrix = np.asarray(embedder.encode(labels), dtype=np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        similarities = matrix @ matrix.T
    except Exception as exc:
        logger.warning("Stage 10 BioLORD clustering failed; using lexical labels: %s", exc)
        return [[x] for x in labels], "lexical_fallback"
    parent = list(range(len(labels)))
    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if similarities[i, j] >= float(threshold):
                union(i, j)
    clusters: dict[int, list[str]] = defaultdict(list)
    for i, label in enumerate(labels):
        clusters[find(i)].append(label)
    return list(clusters.values()), "biolord"


def _pipe(values: Iterable[Any]) -> str:
    return "|".join(sorted({str(v) for v in values if pd.notna(v) and str(v).strip()}))


def summarize_actions(
    raw: pd.DataFrame,
    embedder: Any | None,
    cluster_threshold: float = 0.82,
    top_n: int = 10,
    top_n_departments: int = 5,
) -> tuple[pd.DataFrame, str]:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS), "lexical"
    clusters, method = _semantic_clusters(
        sorted(set(raw["action_norm"].dropna().astype(str))), embedder, cluster_threshold
    )
    investigations: list[dict[str, Any]] = []
    for members in clusters:
        part = raw[raw["action_norm"].isin(members)].copy()
        per_group = part.sort_values(["group_final_rank", "action_norm"], kind="stable").drop_duplicates("group_id")
        freq = Counter(part["canonical_test"].astype(str))
        canonical = max(freq, key=lambda x: (freq[x], -len(x)))
        dept_weights: defaultdict[str, float] = defaultdict(float)
        department_support = part[
            part["department"].notna() & part["department"].astype(str).str.strip().ne("")
        ].drop_duplicates(["group_id", "department"])
        for row in department_support.to_dict("records"):
            if row.get("department"):
                dept_weights[str(row["department"])] += float(row["rank_weight"])
        ordered_departments = sorted(
            dept_weights, key=lambda value: (-dept_weights[value], value)
        )
        department = ordered_departments[0] if ordered_departments else None
        investigations.append({
            "output_type": "investigation", "action": canonical,
            "action_norm": canonical_action(canonical), "department": department,
            "departments": _pipe(ordered_departments),
            "recommendation_basis": "raregraph_action_support",
            "total_weight": round(float(per_group["rank_weight"].sum()), 6),
            "support_groups": int(per_group["group_id"].nunique()),
            "best_supporting_group_rank": int(per_group["group_final_rank"].min()),
            "candidate_ranks": _pipe(per_group["group_final_rank"].astype(int)),
            "action_aliases": _pipe(part["canonical_test"]), "fields": _pipe(part["field"]),
            "supporting_group_ids": _pipe(per_group["group_id"]),
            "supporting_group_names": _pipe(per_group["group_name"]),
            "supporting_disease_ids": _pipe(part["disease_id"]),
            "supporting_disease_names": _pipe(part["disease_name"]),
            "explanation": (
                f"Supported by {int(per_group['group_id'].nunique())} leading disease "
                f"group(s): {_pipe(per_group['group_name']).replace('|', ', ')}."
            ),
        })
    investigations.sort(key=lambda x: (-x["total_weight"], -x["support_groups"], x["best_supporting_group_rank"], x["action_norm"]))
    for i, item in enumerate(investigations, 1):
        item["action_rank"] = i

    referrals: list[dict[str, Any]] = []
    # Derive Output B only from investigations that survive Output A's Top-N
    # cutoff. Weak long-tail actions must not become apparent referrals.
    referral_sources = investigations[:int(top_n)]
    all_departments = sorted({
        department
        for item in referral_sources
        for department in str(item.get("departments") or "").split("|")
        if department
    })
    for department in all_departments:
        part = [
            item for item in referral_sources
            if department in str(item.get("departments") or "").split("|")
        ]
        explicit_referral = any(
            re.search(r"\b(referral|consultation|consult)\b", x["action"], re.I)
            for x in part
        )
        groups = set().union(*(set(x["supporting_group_ids"].split("|")) for x in part)) - {""}
        names = set().union(*(set(x["supporting_group_names"].split("|")) for x in part)) - {""}
        diseases = set().union(*(set(x["supporting_disease_ids"].split("|")) for x in part)) - {""}
        disease_names = set().union(*(set(x["supporting_disease_names"].split("|")) for x in part)) - {""}
        ranks = set().union(*(set(x["candidate_ranks"].split("|")) for x in part)) - {""}
        referrals.append({
            "output_type": "referral" if explicit_referral else "responsible_specialty",
            "action": f"{department} referral" if explicit_referral else department,
            "action_norm": canonical_action(
                f"{department} referral" if explicit_referral else department
            ),
            "department": department,
            "departments": department,
            "recommendation_basis": (
                "explicit_referral_action" if explicit_referral
                else "department_responsible_for_top_investigation"
            ),
            "explanation": (
                f"Prioritize {department} for {', '.join(x['action'] for x in part)}; "
                f"these actions evaluate the leading disease group(s): "
                f"{_pipe(names).replace('|', ', ')}."
            ),
            "total_weight": round(sum(x["total_weight"] for x in part), 6),
            "support_groups": len(groups),
            "best_supporting_group_rank": min(map(int, ranks)) if ranks else np.nan,
            "candidate_ranks": _pipe(ranks), "action_aliases": _pipe(x["action"] for x in part),
            "fields": _pipe(x["fields"] for x in part), "supporting_group_ids": _pipe(groups),
            "supporting_group_names": _pipe(names), "supporting_disease_ids": _pipe(diseases),
            "supporting_disease_names": _pipe(disease_names),
        })
    referrals.sort(key=lambda x: (-x["total_weight"], -x["support_groups"], x["department"]))
    referrals = referrals[:int(top_n_departments)]
    for i, item in enumerate(referrals, 1):
        item["action_rank"] = i
    result = pd.DataFrame(investigations[:int(top_n)] + referrals)
    return result[RECOMMENDATION_COLUMNS], method


def build_next_step_recommendations(
    final_df: pd.DataFrame,
    kg: dict[str, dict[str, Any]],
    embedder: Any | None,
    disease_top_k: int = 10,
    action_top_k: int = 10,
    department_top_k: int = 5,
    subtype_rank_cutoff: int = 30,
    fields: Iterable[str] = ("testing", "initial_evaluations"),
    cluster_threshold: float = 0.82,
    normalized_actions: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if isinstance(fields, str):
        fields = (fields,)
    groups = collapse_to_top_groups(final_df, disease_top_k)
    raw = collect_group_actions(
        groups, kg, fields, all_candidates=final_df,
        normalized_actions=normalized_actions,
        subtype_rank_cutoff=subtype_rank_cutoff,
    )
    recommendations, method = summarize_actions(
        raw, embedder, cluster_threshold, action_top_k, department_top_k
    )
    sources = raw.get("normalization_source", pd.Series(dtype=str))
    registry_mentions = int(sources.eq("llm_registry").sum())
    metadata = {
        "disease_top_k": int(disease_top_k), "action_top_k": int(action_top_k),
        "department_top_k": int(department_top_k), "source_fields": list(fields),
        "subtype_rank_cutoff": int(subtype_rank_cutoff),
        "selected_disease_groups": int(len(groups)), "raw_action_mentions": int(len(raw)),
        "registry_action_mentions": registry_mentions,
        "normalized_registry_loaded": bool(normalized_actions),
        "normalization_method": ("llm_registry+" if registry_mentions else "lexical_fallback+") + method,
        "embedding_model": getattr(embedder, "model_name", None) if embedder is not None else None,
        "cluster_similarity_threshold": float(cluster_threshold),
        "rank_weighting": "reciprocal_group_rank_once_per_action_per_group",
        "subtype_pooling": f"subtypes_with_final_rank_le_{int(subtype_rank_cutoff)}_within_each_final_top_group",
        "department_aggregation": "top_ranked_investigations_only",
    }
    return recommendations, raw, groups, metadata
