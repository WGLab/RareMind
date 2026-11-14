"""Stage 3.5 guideline-grounded, non-gating clinical-triage assessment.

Only structured Stage 1--3 artifacts are consumed. This module never changes
ranking, candidate scores, workflow execution, or later-stage inputs. Stage 3
quality is represented only as rankability, never as patient biology.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from string import Template
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

PROMPT_PATH = Path(__file__).resolve().parents[3] / "configs/prompts/reasoning/case_signal_interpretation.md"
METHOD_VERSION = "raremind-case-signal-v4.0-guideline-grounded-triage"
CASE_CLASSES = {"genetic_signal_present", "control_or_acquired_signal_present", "insufficient_information"}
RANKABILITY = {"rankable", "not_rankable", "indeterminate"}
TESTING = {"testing_supported", "testing_not_supported", "testing_indeterminate"}
CONFIDENCE = {"high", "moderate", "low"}
FLAG_STATES = {"present", "absent", "not_documented"}

_EARLY = re.compile(r"\b(?:congenital|prenatal|antenatal|neonatal|newborn|infan(?:t|tile)|since birth|at birth|first year)\b", re.I)
_REGRESSION = re.compile(r"\b(?:regress\w*|neurodegenerat\w*|lost (?:previously )?(?:acquired )?(?:skills|milestones|abilities)|progressive (?:decline|deterioration))\b", re.I)
_PROGRESSIVE = re.compile(r"\b(?:progressive|worsening|deteriorat\w*|degenerat\w*)\b", re.I)
_ACQUIRED = re.compile(r"\b(?:post[- ]infectious|traumatic|after (?:an? |the )?(?:injury|infection)|medication[- ]induced|drug[- ]induced|toxic exposure|prematur\w*|maternal diabetes|in[- ]utero exposure|isolated injury)\b", re.I)
_STRUCTURAL = re.compile(r"\b(?:dysmorph\w*|malformation|anomal(?:y|ies)|deform\w*|dysplasia|agenesis|aplasia|hypoplasia|atresia|cleft|septal defect|polydactyly|syndactyly|craniosynostosis|micrognathia|organ defect)\b", re.I)
_DD_ID = re.compile(r"\b(?:global developmental delay|developmental delay|intellectual disabilit\w*|cognitive impairment|delayed milestone\w*)\b", re.I)
_EXTREME = re.compile(r"\b(?:very early onset|unusually severe|extreme severity|recurrent miscarriage|multiple primary cancers?|bilateral primary cancer|early[- ]onset (?:cancer|cardiovascular disease|renal failure)|severe reaction to (?:infectious|metabolic) stress)\b", re.I)
_EXTREME_PATH = re.compile(r"\b(?:pheochromocytoma|acoustic neuroma|vestibular schwannoma|medullary thyroid cancer|multiple (?:colon )?polyps|plexiform neurofibroma|multiple exostoses|pediatric malignancy)\b", re.I)
_LAB = re.compile(r"\b(?:severe|profound|extreme|marked) (?:hypoglyc\w*|hypophosphat\w*|hypercholesterol\w*|lactic acidosis|hyperammon\w*)\b|cholesterol\s*(?:>|over)\s*500", re.I)
_PLP = re.compile(r"\b(?:likely pathogenic|pathogenic)\b", re.I)
_NEG_PLP = re.compile(r"\b(?:no|not|without|negative for|did not identify)\b.{0,50}\b(?:likely pathogenic|pathogenic)\b", re.I)
_SENSITIVE = re.compile(r"(?:^|_)(?:mrn|patient_id|note_id|sample_name|visit_id|csn|service_date|absolute_date|birth_date|dob|date_of_birth|true_disease|truth_rank|final_reranked_rank|rare_disease_note_keep)(?:$|_)", re.I)


def _cfg(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return value


def _list(value: Any) -> list[Any]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            return [value] if value.strip() else []
    return [value]


def _bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower().strip() in {"true", "yes", "1", "false", "no", "0"}:
        return value.lower().strip() in {"true", "yes", "1"}
    return default


def _texts(values: Iterable[Any], limit: int = 20) -> list[str]:
    seen, out = set(), []
    for value in values:
        text = str(value or "").strip()
        if text and text.casefold() not in seen:
            seen.add(text.casefold()); out.append(text)
        if len(out) >= limit:
            break
    return out


def _safe(value: Any, depth: int = 0) -> Any:
    """Compact structured data while removing identifiers and absolute dates."""
    value = _plain(value)
    if depth >= 5:
        return str(value)[:400]
    if isinstance(value, Mapping):
        return {str(k): _safe(v, depth + 1) for k, v in list(value.items())[:40]
                if not _SENSITIVE.search(str(k)) and v not in (None, "", [], {})}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v, depth + 1) for v in list(value)[:40]]
    if isinstance(value, str):
        return re.sub(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b", "[date removed]", value[:1000])
    return value


def score_case_signal_features(features: Mapping[str, float | int], config: Any = None):
    """Deprecated v2 helper retained only for historical notebook imports."""
    cfg = config or {}; clip = lambda x: float(min(1, max(0, x)))
    refs = {"raw_top_score": float(_cfg(cfg, "raw_top_reference", 8)), "max_hpo_ic": float(_cfg(cfg, "max_ic_reference", 10)), "high_ic_hpo_count": float(_cfg(cfg, "high_ic_count_reference", 3)), "organ_system_count": float(_cfg(cfg, "organ_system_reference", 8))}
    shape = np.mean([clip(float(features.get("top1_z_score", 0))/5), clip(float(features.get("rank1_rank10_relative_gap", 0))/.25), clip(1-max(0, float(features.get("candidates_within_5_percent", 1))-1)/9), clip(float(features.get("raw_top_score", 0))/max(refs["raw_top_score"], 1e-9))])
    spec = np.mean([clip(float(features.get("max_hpo_ic", 0))/max(refs["max_hpo_ic"], 1e-9)), clip(float(features.get("high_ic_hpo_count", 0))/max(refs["high_ic_hpo_count"], 1e-9)), clip(float(features.get("organ_system_count", 0))/max(refs["organ_system_count"], 1e-9))])
    family = clip(float(features.get("family_history_ordinal", 0))/3)
    components = {"score_shape": 100*shape, "hpo_specificity": 100*spec, "family_history": 100*family}
    return .30*components["score_shape"]+.65*components["hpo_specificity"]+.05*components["family_history"], components, refs


def _phenotypes(state: Any) -> tuple[list[dict], list[dict]]:
    present, absent = {}, {}
    for raw in getattr(state, "normalized_hpo", []) or []:
        item = _plain(raw)
        if not isinstance(item, Mapping) or item.get("attribution", "patient") != "patient":
            continue
        hid = str(item.get("hpo_id") or "")
        if hid:
            (present if item.get("present", True) is True else absent)[hid] = dict(item)
    return list(present.values()), list(absent.values())


def _ptext(item: Mapping[str, Any]) -> str:
    return " ".join(str(item.get(k) or "") for k in ("hpo_name", "mention", "onset", "evidence"))


def _months(item: Mapping[str, Any]) -> float | None:
    for key in ("onset_months", "age_of_onset_months"):
        try:
            if item.get(key) is not None: return float(item[key])
        except (TypeError, ValueError):
            pass
    text = str(item.get("onset") or item.get("onset_text") or "")
    if _EARLY.search(text): return 0.0
    m = re.search(r"(?:age|aged|at)\s*(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?)", text, re.I)
    return (float(m.group(1))*12 if m and m.group(2).lower().startswith(("y", "yr")) else float(m.group(1))) if m else None


def _is_dd(item: Mapping[str, Any], hpo: Any) -> bool:
    if _DD_ID.search(_ptext(item)): return True
    hid = str(item.get("hpo_id") or "")
    if hpo is not None and hid and hasattr(hpo, "get_ancestors"):
        return any(_DD_ID.search(str(hpo.get_name(a))) for a in hpo.get_ancestors(hid, include_self=True))
    return False


def _family(state: Any) -> dict[str, Any]:
    entries = []
    for raw in getattr(state, "family_history", []) or []:
        item = _plain(raw)
        if isinstance(item, Mapping) and (any(_list(item.get(k)) for k in ("diseases", "phenotypes", "genes")) or item.get("affected") is False or item.get("consanguinity") is True):
            entries.append(dict(item))
    affected = [x for x in entries if x.get("affected") is True]
    blob = json.dumps(entries, default=str).lower()
    consang = any(x.get("consanguinity") is True for x in entries) or bool(re.search(r"(?<!no )(?<!not )\bconsanguin", blob))
    rels = [str(x.get("relation") or "relative").lower() for x in affected]
    siblings = sum(any(s in r for s in ("sister", "brother", "sibling")) for r in rels) >= 2
    generations = len(affected) >= 2 and len(set(rels)) >= 2
    return {"status": "documented" if entries else "not_documented", "documented_entries": len(entries), "affected_relatives": len(affected), "consanguinity_documented": consang, "multiple_affected_siblings": siblings, "multiple_generations_affected": generations, "strong_genetic_pattern": consang or siblings or generations or "multiple affected" in blob, "affected_relative_findings": _texts(f"{x.get('relation','relative')}: "+", ".join(_texts(_list(x.get('diseases'))+_list(x.get('phenotypes')), 4)) for x in affected)}


def _genomics(state: Any) -> dict[str, Any]:
    mentions = [_safe(x) for x in _list(getattr(state, "gene_mentions", []))]
    vcf = [_safe(x) for x in _list(getattr(state, "vcf_summary", []))]
    tests = [_safe(x) for x in _list(getattr(state, "testing", []))]
    blob = json.dumps({"mentions": mentions, "vcf": vcf, "testing": tests}, default=str)
    return {"pathogenic_or_likely_pathogenic_variant_documented": bool(_PLP.search(blob) and not _NEG_PLP.search(blob)), "vus_documented": bool(re.search(r"\b(?:VUS|variant of uncertain significance|uncertain significance)\b", blob, re.I)), "negative_or_inconclusive_testing_documented": bool(re.search(r"\b(?:negative|no variant|inconclusive|non-?diagnostic)\b", blob, re.I)), "gene_or_variant_evidence": mentions[:10]+vcf[:10], "diagnostic_testing": tests[:20], "genetic_testing_documented": bool(mentions or vcf or re.search(r"genetic|exome|genome|panel|sequenc", json.dumps(tests), re.I))}


def _phenotype_context(state: Any, hpo: Any, high_ic: float) -> dict[str, Any]:
    present, absent = _phenotypes(state); present.sort(key=lambda x: float(x.get("ic") or 0), reverse=True)
    branches, branch_names = set(), set()
    for x in present:
        hid = str(x.get("hpo_id") or "")
        if hpo is not None and hid:
            branches.update(hpo.get_branches(hid) or set()); branch_names.update(hpo.get_branch_names(hid) or [])
    structural = [x for x in present if _STRUCTURAL.search(_ptext(x))]
    early_structural = [x for x in structural if _months(x) is not None and _months(x) <= 12]
    early = [x for x in present if _months(x) is not None and _months(x) <= 12]
    dd = [x for x in present if _is_dd(x, hpo)]
    regress = [x for x in present if _REGRESSION.search(_ptext(x))]
    blob = " ".join(_ptext(x) for x in present); ics = [float(x.get("ic") or 0) for x in present]
    name = lambda x: str(x.get("hpo_name") or x.get("mention") or x.get("hpo_id"))
    return {"present_count": len(present), "negated_count": len(absent), "present_findings_by_specificity": {"high_ic": [name(x) for x in present if float(x.get("ic") or 0)>=high_ic][:12], "moderate_ic": [name(x) for x in present if 2<=float(x.get("ic") or 0)<high_ic][:12], "general_ic": [name(x) for x in present if float(x.get("ic") or 0)<2][:8]}, "explicitly_negated_findings": [name(x) for x in absent][:10], "ic_statistics": {"maximum": max(ics, default=0), "mean": float(np.mean(ics)) if ics else 0, "median": float(np.median(ics)) if ics else 0}, "high_ic_count": sum(v>=high_ic for v in ics), "organ_system_count": len(branches), "organ_systems": sorted(branch_names), "structural_findings": [name(x) for x in structural][:12], "structural_finding_count": len(structural), "congenital_structural_findings": [name(x) for x in early_structural][:12], "congenital_or_infantile_findings": [name(x) for x in early][:12], "dd_id_findings": [name(x) for x in dd][:8], "dd_id_before_18": any(_months(x) is None or _months(x)<216 for x in dd), "regression_findings": [name(x) for x in regress][:8], "progressive_course_documented": bool(_PROGRESSIVE.search(blob)), "acquired_explanation_mentions": _texts(m.group(0) for m in _ACQUIRED.finditer(blob)), "extreme_presentation_mentions": _texts(m.group(0) for m in _EXTREME.finditer(blob)), "extreme_pathology_mentions": _texts(m.group(0) for m in _EXTREME_PATH.finditer(blob)), "surprising_lab_mentions": _texts(m.group(0) for m in _LAB.finditer(blob))}


def compute_hard_flags(patient_state: Any, hpo: Any, phenotype: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    p = dict(phenotype or _phenotype_context(patient_state, hpo, 5)); fam = _family(patient_state); gen = _genomics(patient_state); flags = []
    def add(rule, source, evidence): flags.append({"rule": rule, "source": source, "evidence": evidence, "implication": "genetic_signal_present"})
    if p["congenital_structural_findings"]: add("ACMG_congenital_anomaly", "ACMG 2021 ES/GS pediatric guideline", "A structural/congenital finding is documented before or during infancy.")
    if p["dd_id_before_18"]: add("ACMG_dd_id", "ACMG 2021 ES/GS pediatric guideline", "Developmental delay or intellectual disability with pediatric/unspecified onset is documented.")
    if p["structural_finding_count"] >= 2: add("multiple_congenital_anomalies", "Family GENES G red flag", f"{p['structural_finding_count']} structural anomaly findings are documented.")
    if p["regression_findings"] or p["progressive_course_documented"]: add("regression_or_neurodegeneration", "Family GENES N red flag", "Regression, neurodegeneration, or a progressive course is documented.")
    if gen["pathogenic_or_likely_pathogenic_variant_documented"]: add("pathogenic_variant_identified", "ACMG/AMP variant classification context", "A pathogenic or likely pathogenic variant is documented.")
    if fam["strong_genetic_pattern"]: add("strong_family_history_pattern", "Family GENES F red flag", "Consanguinity, multiple affected siblings, or multiple affected generations is documented.")
    if p["extreme_presentation_mentions"]: add("extreme_presentation", "Family GENES E red flag", "An explicit early, unusually severe, recurrent, or otherwise extreme presentation is documented.")
    return flags


def _family_genes(p: Mapping[str, Any], fam: Mapping[str, Any]) -> dict[str, str]:
    f = "present" if fam["strong_genetic_pattern"] else ("absent" if fam["status"]=="documented" else "not_documented")
    observed = lambda yes: "present" if yes else ("absent" if p["present_count"] else "not_documented")
    return {"F_family_history": f, "G_groups_of_anomalies": observed(p["structural_finding_count"]>=2), "E_extreme_presentation": observed(bool(p["extreme_presentation_mentions"])), "N_neurodevelopmental": observed(bool(p["dd_id_findings"] or p["regression_findings"])), "E_extreme_pathology": observed(bool(p["extreme_pathology_mentions"])), "S_surprising_labs": "present" if p["surprising_lab_mentions"] else "not_documented"}


def _rankability(gate: Mapping[str, Any] | None) -> tuple[str, dict[str, Any]]:
    gate = dict(gate or {}); status = str(gate.get("status") or "unknown"); n = int(gate.get("clinically_supported_candidate_count") or 0); reason = str(gate.get("reason_code") or "unavailable")
    flat = reason in {"flat_clinically_supported_scores", "flat_clinically_supported_group_scores"}
    label = "not_rankable" if status=="stop" or n<1 else "indeterminate" if flat or n<3 else "rankable"
    return label, {"diagnostic_rankability": label, "gate_status": status, "reason_code": reason, "clinically_supported_candidate_count": n, "clinically_supported_group_count": int(gate.get("clinically_supported_group_count") or 0), "interpretation": "This describes input/model rankability only and is not evidence for or against genetic disease."}


def compile_evidence_packet(patient_state: Any, hpo: Any, diagnostic_gate: Mapping[str, Any] | None, hard_flags: list[dict[str, str]], *, high_ic_threshold: float = 5) -> dict[str, Any]:
    p = _phenotype_context(patient_state, hpo, high_ic_threshold); fam = _family(patient_state); gen = _genomics(patient_state); rank, rank_ev = _rankability(diagnostic_gate); fg = _family_genes(p, fam)
    return {"pre_screen_hard_flags": hard_flags, "phenotype_profile": p, "onset_and_course": _safe(getattr(patient_state, "temporal_view", {})), "family_history": fam, "family_genes_indicators": fg, "family_genes_count": sum(v=="present" for v in fg.values()), "genetic_and_diagnostic_testing": gen, "inheritance_context": _safe(getattr(patient_state, "inheritance_prior", {})), "multisystem_pattern": _safe(getattr(patient_state, "incongruity", {})), "demographics_context_only": _safe(getattr(patient_state, "demographics", {})), "diagnostic_rankability_only": rank_ev, "documentation_quality": {"extraction_diagnostics": _safe(getattr(patient_state, "extraction_diagnostics", {})), "family_history_sanitization": _safe(getattr(patient_state, "family_history_sanitization", {})), "extracted_entity_count": len(getattr(patient_state, "extracted_entities", []) or []), "present_phenotype_count": p["present_count"], "family_history_status": fam["status"], "genetic_testing_documented": gen["genetic_testing_documented"]}, "interpretive_limits": ["Not documented is not absent.", "Negative or inconclusive testing is unresolved, not evidence of a non-genetic case.", "Demographics are context only.", "Stage 3 rankability is model/input quality, not biology.", "No identifiers, absolute dates, truth labels, or candidate diagnoses are included."], "_deterministic_rankability": rank}


def _fallback(packet: Mapping[str, Any]) -> dict[str, Any]:
    hard = packet["pre_screen_hard_flags"]; p = packet["phenotype_profile"]; count = int(packet["family_genes_count"]); evidence = [f"{x['rule']} ({x['source']}): {x['evidence']}" for x in hard]
    if p["organ_system_count"]>=3 and p["high_ic_count"]: evidence.append("Multisystem findings include at least one highly specific phenotype.")
    genetic = bool(hard or count>=2 or evidence); gaps = []
    if p["present_count"]<2: gaps.append("Fewer than two present phenotypes are documented.")
    if packet["family_history"]["status"]=="not_documented": gaps.append("Family history is not documented.")
    if not packet["genetic_and_diagnostic_testing"]["genetic_testing_documented"]: gaps.append("Genetic testing status/results are not documented.")
    return {"case_signal_class": "genetic_signal_present" if genetic else "insufficient_information", "diagnostic_rankability": packet["_deterministic_rankability"], "testing_assessment": "testing_supported" if genetic else "testing_indeterminate", "confidence": "high" if len(hard)>=2 else "moderate" if hard else "low", "review_required": not bool(hard), "family_genes_flags": dict(packet["family_genes_indicators"]), "family_genes_count": count, "organ_systems_involved": int(p["organ_system_count"]), "acmg_hard_indication_met": any(x["rule"].startswith("ACMG_") for x in hard), "proportionality_test": {"acquired_cause_documented": bool(p["acquired_explanation_mentions"]), "acquired_cause_description": ", ".join(p["acquired_explanation_mentions"]) or None, "explains_severity": None, "explains_pattern": None, "explains_timing": None, "passes_proportionality": None}, "clinical_evidence_for_genetic_signal": evidence, "clinical_evidence_for_control_or_acquired_signal": [], "documentation_gaps": gaps, "extraction_quality_concerns": [], "ranking_quality_evidence": [packet["diagnostic_rankability_only"]["interpretation"]], "testing_rationale": (evidence or gaps)[:4], "summary": "The note snapshot contains guideline-grounded genetic red flags; this is a triage signal, not a diagnosis." if genetic else "The structured evidence is insufficient for a reliable genetic-versus-acquired assessment; missing documentation is not negative evidence.", "limitations": ["This assessment applies to the available note snapshot, not permanent patient status.", "This is not a calibrated probability or confirmed diagnosis."], "source": "deterministic_guideline_fallback"}


def _validate_schema(response: Any) -> dict[str, Any] | None:
    if isinstance(response, str):
        try: response = json.loads(response)
        except Exception: return None
    if not isinstance(response, Mapping) or response.get("case_signal_class") not in CASE_CLASSES or response.get("diagnostic_rankability") not in RANKABILITY or response.get("testing_assessment") not in TESTING or response.get("confidence") not in CONFIDENCE: return None
    flags = response.get("family_genes_flags") or {}; expected = {"F_family_history", "G_groups_of_anomalies", "E_extreme_presentation", "N_neurodevelopmental", "E_extreme_pathology", "S_surprising_labs"}
    if not isinstance(flags, Mapping) or set(flags)!=expected or any(v not in FLAG_STATES for v in flags.values()): return None
    out = dict(response)
    for key in ("clinical_evidence_for_genetic_signal", "clinical_evidence_for_control_or_acquired_signal", "documentation_gaps", "extraction_quality_concerns", "ranking_quality_evidence", "testing_rationale", "limitations"): out[key] = _texts(_list(out.get(key)), 20)
    out.update(family_genes_flags=dict(flags), family_genes_count=sum(v=="present" for v in flags.values()), organ_systems_involved=int(out.get("organ_systems_involved") or 0), review_required=_bool(out.get("review_required"), out["confidence"]=="low"), summary=str(out.get("summary") or "").strip(), proportionality_test=dict(out.get("proportionality_test") or {}), source="llm_guideline_assessment")
    return out


def _llm(llm: Any, packet: Mapping[str, Any]) -> dict[str, Any] | None:
    if llm is None or not PROMPT_PATH.is_file(): return None
    public = {k:v for k,v in packet.items() if not k.startswith("_")}
    user = Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(evidence_packet=json.dumps(public, ensure_ascii=False, indent=2, default=str))
    return _validate_schema(llm.chat("You are a clinical-genetics triage assistant. Return strict JSON only; do not diagnose or name a disease.", user, task="extraction"))


def validate_llm_output(assessment: Mapping[str, Any], packet: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    out, changes = dict(assessment), []; hard = packet["pre_screen_hard_flags"]
    out.update(diagnostic_rankability=packet["_deterministic_rankability"], family_genes_flags=dict(packet["family_genes_indicators"]), family_genes_count=int(packet["family_genes_count"]), organ_systems_involved=int(packet["phenotype_profile"]["organ_system_count"]), acmg_hard_indication_met=any(x["rule"].startswith("ACMG_") for x in hard))
    if hard and out.get("case_signal_class")!="genetic_signal_present": out["case_signal_class"]="genetic_signal_present"; changes.append("llm_override_by_hard_rule")
    if out["acmg_hard_indication_met"] and out.get("testing_assessment")!="testing_supported": out["testing_assessment"]="testing_supported"; changes.append("testing_override_by_acmg_hard_indication")
    if out["family_genes_count"]>=2 and out.get("case_signal_class")=="control_or_acquired_signal_present": out["review_required"]=True; changes.append("control_with_multiple_family_genes_flags_requires_review")
    if out.get("case_signal_class")=="genetic_signal_present" and not out.get("clinical_evidence_for_genetic_signal"): out["review_required"]=True; changes.append("genetic_class_without_listed_evidence_requires_review")
    out["post_validation_overrides"] = changes
    return out, changes


def case_signal_gate_decision(assessment: Mapping[str, Any], config: Any = None) -> dict[str, Any]:
    """Return the optional Stage 3.5 gate decision without mutating assessment.

    Gating is deliberately opt-in. By default, enabling it stops acquired/control
    and insufficient-information snapshots, while review status alone remains
    advisory unless ``stop_on_review_required`` is also enabled.
    """
    gating = _cfg(config or {}, "gating", {}) or {}
    enabled = bool(_cfg(gating, "enabled", False))
    stop_classes = set(_list(_cfg(gating, "stop_classes", [
        "control_or_acquired_signal_present", "insufficient_information",
    ])))
    invalid = stop_classes - CASE_CLASSES
    if invalid:
        raise ValueError(f"Unknown Stage 3.5 gating classes: {sorted(invalid)}")
    klass = str(assessment.get("case_signal_class") or "")
    class_triggered = klass in stop_classes
    review_triggered = bool(
        _cfg(gating, "stop_on_review_required", False)
        and assessment.get("review_required") is True
    )
    triggered = enabled and (class_triggered or review_triggered)
    reasons = []
    if class_triggered:
        reasons.append(f"case_signal_class={klass}")
    if review_triggered:
        reasons.append("review_required=true")
    return {
        "enabled": enabled,
        "status": "stop" if triggered else "pass",
        "triggered": triggered,
        "case_signal_class": klass or None,
        "stop_classes": sorted(stop_classes),
        "stop_on_review_required": bool(_cfg(gating, "stop_on_review_required", False)),
        "trigger_reasons": reasons if triggered else [],
        "reason_code": "stage3_5_case_signal_gate" if triggered else "stage3_5_gate_not_triggered",
        "explanation": (
            "Stage 3.5 optional gating criteria were met: " + ", ".join(reasons)
            if triggered else "Stage 3.5 optional gating criteria were not met."
        ),
    }


def build_case_signal_assessment(*, patient_state: Any, ranked_df: pd.DataFrame, hpo: Any, config: Any = None, llm: Any = None, diagnostic_gate: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build Stage 3.5. ``ranked_df`` is deliberately discarded to prevent leakage."""
    del ranked_df
    cfg = config or {}; high_ic = float(_cfg(cfg, "high_ic_threshold", 5)); p = _phenotype_context(patient_state, hpo, high_ic); hard = compute_hard_flags(patient_state, hpo, p); packet = compile_evidence_packet(patient_state, hpo, diagnostic_gate, hard, high_ic_threshold=high_ic); fallback = _fallback(packet); llm_result = None; error = None
    if bool(_cfg(cfg, "llm_interpretation", True)):
        try: llm_result = _llm(llm, packet)
        except Exception as exc: error = str(exc)
    final, changes = validate_llm_output(llm_result or fallback, packet); public = {k:v for k,v in packet.items() if not k.startswith("_")}
    optional_gate_enabled = bool(_cfg(_cfg(cfg, "gating", {}) or {}, "enabled", False))
    result = {"stage": "3.5", "purpose": "non-gating guideline-grounded clinical-triage assessment", **final, "hard_flags": hard, "evidence_packet": public, "diagnostic_signal_assessment": public["diagnostic_rankability_only"], "llm_assessment": llm_result, "llm_error": error, "assessment_itself_changes_pipeline_execution": False, "optional_gate_enabled": optional_gate_enabled, "pipeline_continues_regardless_of_prediction": not optional_gate_enabled, "score_is_calibrated_probability": False, "method": {"version": str(_cfg(cfg, "method_version", METHOD_VERSION)), "architecture": "deterministic guideline pre-screen + bounded LLM assessment + post-validation", "uses_existing_stages": [1,2,3], "stage3_used_only_for_rankability": True, "candidate_names_or_ranks_supplied_to_llm": False, "deterministic_fallback_available": True, "post_validation_override_count": len(changes), "guideline_sources": [{"name":"ACMG 2021 pediatric ES/GS guideline","doi":"10.1038/s41436-021-01242-6","pmid":"34211152"},{"name":"Family GENES genetic red flags","doi":"10.1016/j.pop.2004.04.010","pmid":"15331244"}], "calibration_status": "categorical triage assessment; not a calibrated diagnostic probability"}}
    result.update(predicted_class=result["case_signal_class"], classification_confidence=result["confidence"], signal_category={"high":"high","moderate":"intermediate","low":"low"}[result["confidence"]], confidence_score=None)
    result["interpretation"] = {"classification": result["case_signal_class"], "confidence": result["confidence"], "review_required": result["review_required"], "summary": result["summary"], "reasons": (result["clinical_evidence_for_genetic_signal"]+result["clinical_evidence_for_control_or_acquired_signal"])[:4], "uncertainty": result["documentation_gaps"][:4], "caveat": "This note-snapshot triage assessment is not a diagnosis or calibrated probability.", "source": result.get("source")}
    return result
