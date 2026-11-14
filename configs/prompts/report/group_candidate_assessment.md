# Group-level candidate assessment

## Task

Generate a clinical assessment of one fixed disease group. Preserve the supplied group rank.

## Patient summary

${patient_summary}

## Family-history summary

${family_summary}

## Disease group

- Name: `${group_name}`
- MONDO ID: `${group_id}`
- Group rank: `${rank}`
- Displayed groups: `${n_candidates}`
- Represented members: `${member_count}`

## Ranked representatives from the final Stage 8 disease ranking

${representative_subtypes}

This list is the complete, authorized representative-subtype set for this
group. Each record contains its final Stage 8 exact-disease rank.
Use only diseases in this list as subtypes. Diseases appearing in group
pairwise comparisons are competing disease groups, never subtypes of this
group. Do not add, infer, or rename representative subtypes.

## Group and representative-subtype knowledge-graph context

${group_kg_context}

## Group pairwise comparisons

${pairwise}

## Group score fields

These are relative values, not probabilities.

${scores}

${patient_evidence}

## Structured family history

${family_history}

## Required assessment sections

Use exactly these labeled sections:

- `GROUP OVERVIEW:` Define the shared syndrome or mechanism using supplied knowledge-graph evidence only.
- `EVIDENCE SUPPORTING THE GROUP:` Connect documented patient findings to evidence shared by or representative of the group. Distinguish group-wide evidence from evidence specific to a listed representative.
- `DOCUMENTED CONTRADICTIONS OR NEGATIVE TESTING:` Include only explicit patient negatives or completed tests. Do not treat undocumented findings as absent.
- `SUBTYPE RESOLUTION:` Name the ranked representative subtypes, including their supplied Stage 8 ranks, and explain which remain plausible and which supplied findings, genes, tests, or examinations could distinguish them. Do not claim that one subtype is established.
- `RELATIVE PRIORITIZATION:` In 1–3 sentences, explain why this fixed group rank
  is below stronger higher-ranked groups when applicable, using documented positive evidence,
  explicit contradictions, completed testing, or supplied pairwise comparisons.
  Never use an undocumented hallmark as the reason for deprioritization. If no
  supported comparison is available, state that briefly rather than inventing one.
- `INFORMATION TO CLARIFY:` Ask only the most discriminating unresolved questions supported by the supplied context.
- `OVERALL ASSESSMENT:` Give a concise patient-specific explanation of why the group deserves its fixed rank. The group score is not a diagnostic probability. Do not change the ranking.

