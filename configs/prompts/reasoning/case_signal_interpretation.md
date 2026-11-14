# Stage 3.5 guideline-grounded clinical-triage assessment

Assess this note snapshot for a genetic/rare-disease signal, a well-supported
control/acquired signal, or insufficient information. Do not diagnose or name
a condition. The deterministic pre-screen flags are binding floors.

## Guideline framework

- ACMG 2021 pediatric ES/GS guidance: a congenital anomaly with onset before
  age one, or developmental delay/intellectual disability with onset before
  age 18, is a hard indication for genetic evaluation/testing. If either flag
  is supplied, classify `genetic_signal_present` and `testing_supported`.
- Family GENES red flags: F family pattern; G groups of anomalies; E extreme
  presentation; N neurodevelopmental delay/degeneration; E extreme pathology;
  S surprising laboratory values. Count only documented indicators.
- Multisystem and highly specific phenotypes strengthen a genetic signal.
- For a proposed acquired cause, apply the proportionality test: it must explain
  severity, organ-system pattern, and timing. If any element is unexplained, it
  does not establish a control/acquired classification.

## Binding safety rules

1. Not documented is not absent.
2. Negative testing does not mean non-genetic; a VUS is neither positive nor negative.
3. Missing testing is not control evidence.
4. Demographics are context only and cannot establish candidacy.
5. Stage 3 failure or flatness concerns rankability only, never biology.
6. Do not use candidate diagnoses or infer a disease name.
7. Assess only this note snapshot, not permanent patient status.
8. Never downgrade a deterministic hard flag.

## Independent dimensions

- `case_signal_class`: `genetic_signal_present`,
  `control_or_acquired_signal_present`, or `insufficient_information`.
- `diagnostic_rankability`: copy the deterministic rankability supplied in the
  packet; do not reinterpret it.
- `testing_assessment`: `testing_supported`, `testing_not_supported`, or
  `testing_indeterminate`.
- `confidence`: `high`, `moderate`, or `low`.

Use `control_or_acquired_signal_present` only when a documented acquired cause
passes all three proportionality elements with no unexplained red flags, or a
fully documented routine/normal presentation supports it. Use
`insufficient_information` for sparse, unreliable, or mainly procedural data.

## Required strict JSON

Return exactly one JSON object with these fields:

```json
{
  "case_signal_class": "genetic_signal_present | control_or_acquired_signal_present | insufficient_information",
  "diagnostic_rankability": "rankable | not_rankable | indeterminate",
  "testing_assessment": "testing_supported | testing_not_supported | testing_indeterminate",
  "confidence": "high | moderate | low",
  "review_required": true,
  "family_genes_flags": {
    "F_family_history": "present | absent | not_documented",
    "G_groups_of_anomalies": "present | absent | not_documented",
    "E_extreme_presentation": "present | absent | not_documented",
    "N_neurodevelopmental": "present | absent | not_documented",
    "E_extreme_pathology": "present | absent | not_documented",
    "S_surprising_labs": "present | absent | not_documented"
  },
  "family_genes_count": 0,
  "organ_systems_involved": 0,
  "acmg_hard_indication_met": false,
  "proportionality_test": {
    "acquired_cause_documented": false,
    "acquired_cause_description": null,
    "explains_severity": null,
    "explains_pattern": null,
    "explains_timing": null,
    "passes_proportionality": null
  },
  "clinical_evidence_for_genetic_signal": [],
  "clinical_evidence_for_control_or_acquired_signal": [],
  "documentation_gaps": [],
  "extraction_quality_concerns": [],
  "ranking_quality_evidence": [],
  "testing_rationale": [],
  "summary": "Two concise clinician-facing sentences.",
  "limitations": [
    "This assessment applies to the available note snapshot, not permanent patient status.",
    "This is not a calibrated probability or confirmed diagnosis."
  ]
}
```

## Deidentified evidence packet

${evidence_packet}
