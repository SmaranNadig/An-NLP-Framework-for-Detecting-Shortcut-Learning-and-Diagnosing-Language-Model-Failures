# Methodology

Benchmark Forensics asks whether an NLI model's benchmark score reflects understanding of the
inference or a **shortcut**: a surface cue that happens to correlate with the gold label. It
edits test items in linguistically controlled ways, checks that each edit is a valid test,
re-queries the model, and reports failures as *behavioural evidence* with uncertainty.

## 1. NLP background

| Concept | Where it is used |
|---|---|
| **Natural Language Inference** (premise ⊨ hypothesis?): entailment / neutral / contradiction | the task; MNLI-trained target models |
| **HANS heuristics** (McCoy et al., 2019): *lexical overlap*, *subsequence*, *constituent* | `research/nlp.py` features; HANS benchmark; synthetic overlap model |
| **Dependency parsing** (spaCy): `nsubj`, `dobj`, `nsubjpass`, `agent`, `neg`, `aux` relations | role reversal, passivization, negation, re-parse validation, syntactic displacement |
| **Predicate–argument structure / semantic roles** (agent vs patient) | role-reversal label rule: `s-v-o` entailed ⇒ `o-v-s` not entailed unless the premise also states it |
| **Negation scope** and **quantifier/modal scope** | negation is applied only when no quantifier, modal or disjunction could make its effect unpredictable |
| **Verb morphology / inflection** (lemminflect): do-support, participles, agreement | `did not examine`, `was examined by`, plural agreement checks |
| **Named entity recognition** (PERSON) | entity substitution |
| **Voice alternation** (active ↔ passive) as meaning-preserving paraphrase | passivization invariance test |
| **Language-model fluency** (DistilGPT-2 token negative log-likelihood) | flags ungrammatical edits |
| **Sentence embeddings** (all-MiniLM-L6-v2 cosine) | topic-drift screen only; they are known to be insensitive to negation and argument order |
| **Mutual entailment as paraphrase test** | passivized hypothesis must entail and be entailed by the original |
| **Behavioural testing** (CheckList, Ribeiro et al., 2020): invariance / directional / minimum-functionality | every intervention declares its test type |
| **Stress tests** (Naik et al., 2018): tautology distractors (`and true is true`) | distractor family |

## 2. Data

| Dataset | Use | Notes |
|---|---|---|
| HANS evaluation set (commit-pinned GitHub) | intervention source (MVP) and held-out heuristic challenge | binary labels; three-class predictions mapped explicitly: neutral and contradiction become non-entailment |
| MNLI validation-matched (GLUE parquet, pinned hub commit) | natural-text intervention source; in-distribution baseline | three-class |
| ANLI R1 dev (pinned hub commit) | adversarial held-out generalization | three-class |

Subsets are stratified (HANS by heuristic × subcase, MNLI/ANLI by label) with a fixed seed.
All transformations of a parent sample stay with that parent (group splits in every CV), so
siblings never leak across folds. Official test labels are never used.

## 3. Interventions and label rules

| Family | Type | Edit | Expected label | Declines when |
|---|---|---|---|---|
| role_reversal | directional (hypothesis) / MFT (premise copy) | swap the `nsubj` and `dobj` subtrees of the root verb | non-entailment | symmetric verb (*meet, marry…*), pronoun arguments, an **inanimate argument** (animacy: PERSON/NORP/ORG entity or animate-noun lexicon — the swap would break the verb's selectional restrictions), agreement would break, negation/quantifier present, premise also states the reversed triple |
| negation | directional | `did/does/do not` + lemma, or aux/copula + `not` | contradiction (3-class) / non-entailment (HANS) | gold ≠ entailment, premise or hypothesis already negated, scope-ambiguous words |
| distractor | invariance | unrelated sentence after premise, or tautology conjoined to hypothesis | unchanged | every distractor shares a content lemma with the pair |
| entity_substitution | invariance | rename one PERSON entity or occupation noun everywhere in P and H (plural + article aware) | unchanged | nothing shared by P and H |
| passivization | invariance | `X V-ed Y` → `Y was V-en by X` (number agreement, adverbs, trailing adjuncts kept) | unchanged | not a simple active transitive, aux/particle/dative, non-passivizable verb (*have, cost, resemble…*) |

## 4. Validation

A candidate only counts as a test, and its failure only counts as a validated failure, if it is
**accepted**:

1. **Rules** (deterministic) → *rejected* if any fail: text changed, expected label defined,
   sane length, no doubled word, punctuation, and an **intended-edit check on the re-parsed
   output** (e.g. the reversed triple is really the new root triple, the passive really has
   `nsubjpass` + `agent`, exactly one negation was added).
2. **Fluency**: DistilGPT-2 NLL increase > 1.5 nats/token → *uncertain*.
3. **Per-family semantic checks** (each check is applied only where it measures the right thing):
   * *passivization* — MiniLM cosine(H, H′) ≥ 0.70 **and** mutual entailment H ⇔ H′ ≥ 0.5 under
     the judge (paraphrase = bidirectional entailment);
   * *negation* — the judge must classify (H, H′) as **contradiction**, i.e. the edit really
     negates the proposition rather than a modifier;
   * *distractor* — the added material must be unrelated: max cosine to P and to H < 0.35;
   * *role reversal / entity substitution* — no embedding threshold. Sentence embeddings are
     nearly invariant to argument order (MiniLM: "The doctor paid the lawyer." vs "The lawyer paid
     the doctor." cosine 0.993) and only weakly sensitive to negation (0.783 for "saw" vs "did not
     see", above a 0.70 paraphrase threshold), so cosine cannot validate these edits; the
     re-parse check in step 1 does.
4. **Independent NLI judge** (`cross-encoder/nli-distilroberta-base`, different architecture and
   training data from every target). Its verdict on the full transformed pair (P′, H′) is
   **recorded but does not veto** in the default `full` mode. Reason: the judge was trained on
   the same MNLI-style data and shares the lexical-overlap heuristic — on HANS it agreed with the
   role-reversal label rule on only 18 of 161 pairs. Vetoing on it would silently remove exactly
   the tests that expose the shortcut. The `strict` mode restores the veto as an ablation.

Uncertain candidates are kept for human review but never earn reward. The *strict*, *rules only*
and *no validation* ablations measure how much each layer changes the failure counts.

**Failure definition** (default `checklist`, after Ribeiro et al., 2020): an *invariance* test
fails when the prediction changes from the original; a *directional* or *MFT* test fails when the
prediction differs from the expected label. Accuracy metrics use `incorrect` (wrong vs expected
label) separately, so pre-existing errors are not counted as invariance failures. The `incorrect`
and `induced` (wrong now, right before) definitions are available as options.

Human review: `python -m research.cli review RUN_ID` exports a CSV stratified by intervention
× automatic state, and the dashboard's **Human review** tab records judgements
(see `docs/ANNOTATION_GUIDE.md`). Precision of automatic acceptance is reported with Wilson
intervals. **No human labels are produced automatically.**

## 5. Adaptive selection (RQ1)

Arms are intervention families. For each original sample (shuffled by seed) the policy picks
untried families until it has spent `per_sample_budget` target queries or run out of families;
the run stops at the global budget `B`.

* reward `r = 1[new unique validated failure] − λ·1[target query] − μ·1[repeat of a known failure input]`;
  not-applicable, rejected and uncertain candidates get `r = 0` and cost no target query
  (their generation and judge costs are logged separately).
* **fixed**: template order; **random**: uniform over untried arms (p logged);
  **UCB1**: `mean_j + c·sqrt(log(t+1)/n_j)`; **LinUCB** (Li et al., 2010): disjoint ridge
  regression per arm on 15 context features (gold label, original prediction correctness and
  confidence, lexical/content overlap, subsequence, SVO presence, negation, lengths, failures
  so far on this sample). Context uses only information available *before* the test.
* Policies are compared at **equal target-query budgets** (50% of the exhaustive count) over
  10 seeds; paired bootstrap over seeds gives a CI for the difference versus random.
  The exhaustive run is the CheckList-style "run every test" reference.

Unique failure = first failure on a given normalised (premise, hypothesis) input. Identical
repeated requests within a run are served from a per-run cache and cost nothing.

## 6. Diagnosis (RQ2)

Features per evaluated attempt: intervention type, test type, original correctness, prediction
flip, predicted entailment, confidence drop on the originally predicted label, lexical overlap
after the edit and its change, **syntactic displacement** (share of hypothesis SVO triples whose
roles are swapped relative to the premise), negation delta, length delta, bigram overlap,
judge confidence, and cross-model failure rate on the same candidate.

* *flip-only* baseline: intervention family → category.
* *rules*: evidence-based multi-label rules (e.g. role-reversal failure with ≥90% overlap and an
  entailment prediction ⇒ `lexical_overlap_shortcut` + `syntactic_role_failure`).
* *logistic regression*: one-vs-rest, balanced classes, 5-fold **GroupKFold by parent sample**.

Ground truth comes from **synthetic models whose decision procedure is known by construction**:
full-overlap ⇒ entailment; negation word ⇒ contradiction; long premise ⇒ non-entailment;
bigram overlap ⇒ entailment. Ground truth is assigned **per failure** from the branch that
produced the failing prediction: the negation-cue and length models fall back to an overlap rule,
and failures from that fallback are lexical-overlap failures, not the planted shortcut.
A distractor that adds a negation word (Naik et al.'s "and false is not true") and moves the
prediction away from entailment is attributed to `negation_failure`: the model is reading *not*
as a contradiction cue instead of as an operator with scope. Every diagnosis carries
`verification = behavioral_evidence_only`.

## 7. Predictive validity (RQ3)

For every target model (five BERT-family checkpoints of different sizes, plus the four synthetic
models) we compute per-family failure rates on **MNLI-derived** tests and correlate them
(Spearman, bootstrap CI) with error on **independently constructed** sets: HANS non-entailment
subsets per heuristic and ANLI R1. The accuracy-only baseline uses MNLI error as the predictor,
which tests whether diagnostics add information beyond the benchmark score (H3).

Role reversal is **barely applicable** to MNLI (5 valid tests from 1000 pairs): it needs one active
transitive root clause with two animate, non-pronominal arguments, and MNLI's long multi-clause
sentences almost never qualify (600-pair sample: 79% no such root clause, 11% inanimate argument,
10% pronoun). Its RQ3 score is therefore illustrative only. We report this
rather than relax the animacy constraint, which would produce swaps that violate selectional
restrictions ("a hot air balloon is flying this fellow").

## 8. Metrics

Original accuracy; accuracy on accepted transformed tests; **matched accuracy drop** (paired
bootstrap over parents that have at least one evaluated test; MFT cases are excluded because
they are new items, not perturbations); invariance violation rate; directional failure rate;
failure discovery efficiency; attribution macro-F1 and per-class P/R/F1; Spearman ρ; and cost
(target queries, judge queries, generation attempts, wall-clock). Proportions carry Wilson 95%
intervals.

## 9. Limitations

* Behavioural failures do not reveal internal mechanisms, and nothing here detects training-data
  contamination.
* The judge is a fallible model; human review is required before claiming validation precision.
* Template-heavy HANS makes some families inapplicable; MNLI applicability is lower and
  reported per family.
* Synthetic ground truth is clean by design; attribution on real models is harder and needs
  human-labelled cases.
* Few target models means RQ3 correlations have wide intervals.
* Similar adaptive-testing work may exist under other names; novelty is not claimed without a
  systematic literature review.
