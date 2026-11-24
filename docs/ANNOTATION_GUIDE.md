# Annotation guide (human review)

Purpose: estimate how often automatic validation is right, and build human-labelled
diagnostic cases. Annotate in the dashboard (**Experiment → Human review**) or fill the CSV
exported with `python -m research.cli review RUN_ID` (`data/annotations/`).

The automatic decision is hidden while you annotate, so you are not anchored by it.

## For each transformed pair decide

1. **Valid test?** (`human_valid` = yes/no). Mark *no* if any of these hold:
   * the sentence is ungrammatical or unnatural enough that a reader would stumble;
   * the edit is not the intended one (e.g. the wrong noun phrase was moved);
   * the expected label is wrong or genuinely ambiguous.
2. **Correct label** (`human_label`), only if it differs from the expected label.
   Use entailment / neutral / contradiction, or entailment / non_entailment for HANS items.
3. **Category** (`human_category`, optional, for failures): lexical_overlap_shortcut,
   negation_failure, syntactic_role_failure, irrelevant_context_sensitivity,
   paraphrase_inconsistency, entity_failure, unclassified.

## Family-specific notes

* **Role reversal**: "The patient examined the doctor" from "The doctor examined the patient"
  is non-entailment. Mark invalid if the verb is effectively symmetric in context.
* **Negation**: P entails H, so P contradicts not-H. Mark invalid if the negation lands on the
  wrong verb or changes scope ("not all" vs "all not").
* **Distractor**: the added sentence must be irrelevant to the inference.
* **Entity substitution**: all mentions must be renamed consistently, including plurals and articles.
* **Passivization**: meaning must be identical; watch for verbs that do not passivize naturally.

Aim for at least 10 items per (intervention × automatic state) cell. Two annotators on a
shared subset let you report agreement (Cohen's κ).
