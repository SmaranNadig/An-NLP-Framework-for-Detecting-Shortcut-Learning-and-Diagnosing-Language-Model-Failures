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
| **Subsequence / constituent heuristics** (McCoy et al., 2019) | subsequence and constituent families (v2) |
| **Veridicality** of embedding operators (*possible that*, *claimed that*) | constituent family label rule (v2) |
| **Hyponymy / hypernymy and monotonicity** (MoNLI, Geiger et al., 2020) | hypernym family (v2) |
| **Contrast sets** and contrast consistency (Gardner et al., 2020) | robustness metric (v2) |
| **Annotation artifacts** (Gururangan et al., 2018; Poliak et al., 2018) and **competency problems** (Gardner et al., 2021) | artifact study, hypothesis-only probe (v2) |
| **Feature attribution**: occlusion / erasure (Li et al., 2016), Integrated Gradients (Sundararajan et al., 2017) | RQ2 evidence, white-box saliency study (v2) |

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
| subsequence (v2) | MFT | from `N1 prep N2 V…` build H = `N2 V…`, a contiguous substring of P | non-entailment | no single nominal subject with a prepositional modifier ending in a noun, accompaniment prepositions (*with, alongside, among…*, which can share the predicate), inanimate noun, agreement change, negation/quantifier/modal |
| constituent (v2) | directional (entailed pairs) / MFT | P′ = `It is possible that` / `Someone claimed that` / `It was rumored that` / `The reporter suspected that` + P; MFT: H′ = P | neutral (3-class) / non-entailment (binary) | multi-sentence or quoted premise, > 40 words |
| hypernym (v2) | MFT | replace one noun by its hypernym from a hand-checked is-a lexicon (dog → animal, doctor → person); *upward*: P ⊨ P[general]; *reverse*: P[general] ⊭ P | entailment / non-entailment | negation, quantifier, modal or conditional (downward or non-monotone context), noun inside an embedded clause or compound |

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

**Judge ensemble (v2).** The single DistilRoBERTa judge is replaced by three judges from different
families and training regimes: DeBERTa-v3-large trained on MNLI+FEVER+ANLI+LingNLI+WANLI, RoBERTa-large
trained on SNLI+MNLI+FEVER+ANLI, and Qwen2.5-1.5B-Instruct used zero-shot (deterministic scoring of the
next-token probabilities of *yes / maybe / no*). The ensemble verdict is a reliability-weighted vote:
each judge's vote counts w = log((K−1)p/(1−p)), where p is its accuracy on a held-aside calibration set
(500 MNLI validation-mismatched + 500 HANS pairs outside the processed subset; p clipped to [0.05, 0.95];
weights in `configs/judge_weights.json`, rebuilt with `python -m research.cli calibrate-judges`). Ties go
to the highest mean probability. A plain majority let the two weaker judges outvote DeBERTa-large. ANLI/WANLI training makes the first two much less prone to the
lexical-overlap heuristic, and the LLM was never fine-tuned on MNLI, so the judges do not all share
the targets' training set. A judge can never be a target. `judges: legacy` restores the v1 judge, and
the study reports each judge's accuracy on gold items, its agreement with the rule label per family,
and pairwise Cohen's κ (`reports/results/judges_*.json`).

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
* **Thompson sampling** (v2): Beta-Bernoulli posterior per arm, success = new unique validated failure;
  the selection probability is estimated by Monte Carlo for the action log.
* **Sliding-window UCB** (v2, Garivier & Moulines, 2011): UCB statistics over the last W = 200 pulls,
  because failures in a family dry up as its unique failures are found (non-stationary rewards).
* **Oracle** (study only): knows from the exhaustive run which families fail on each sample. Regret =
  (oracle efficiency − policy efficiency) / oracle efficiency.
* **Room for selection** (v2): per sample, the number of families that yield an accepted test. When
  most samples offer ≤ k tests, every policy runs the same tests and cannot differ; this is reported
  per dataset and explains the MNLI null result.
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
* *rules + occlusion* (v2): occlusion (leave-one-word-out) attribution toward the failing prediction,
  reduced to the share of positive mass on overlapping words, new hypothesis words, premise-only
  context and negation cues. The **cue** categories (lexical overlap, negation, irrelevant context)
  are then decided by where the decision actually rested (a group needs ≥ 50% of the mass and the
  largest single-word drop must be ≥ 0.05; thresholds fixed before evaluation); the **structural**
  categories still come from the rules. Occlusion is model-agnostic, so it also runs on the synthetic
  models; its features are added to logistic regression as well.
* *white-box saliency* (v2): Integrated Gradients (32 steps, [PAD] baseline, special tokens kept) on
  failed vs passed tests of each family for every neural target that accepts `inputs_embeds`
  (BART's classification head does not). It asks whether the model leans *more* on overlapping
  words exactly when it fails.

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

For every target model (v2: twelve neural checkpoints — the BERT tiny→medium ladder and DistilBERT,
DeBERTa-v3 xsmall/small/base, RoBERTa-large-MNLI, BART-large-MNLI and an ANLI-trained DeBERTa-v3-base
— plus the four synthetic models) we compute per-family failure rates on **MNLI-derived** tests and correlate them
(Spearman, bootstrap CI) with error on **independently constructed** sets: HANS non-entailment
subsets per heuristic and ANLI R1. The accuracy-only baseline uses MNLI error as the predictor,
which tests whether diagnostics add information beyond the benchmark score (H3).

v2 statistics: with n ≈ 12–16 models the asymptotic p-value is unreliable, so every test also reports
a **permutation p-value** (20,000 permutations; exact enumeration for n ≤ 8), **Holm-adjusted**
p-values across all tests, a **leave-one-model-out** ρ range (a correlation carried by one model shows
up as a large swing), and the **partial ρ controlling for accuracy**. A model trained on the held-out
set (the ANLI-trained DeBERTa) is **excluded** from tests whose target is ANLI error. Results are
reported for all models and for real neural models only (the synthetic models are not neural and
can dominate a rank correlation). The test list (diagnostic → held-out target) was fixed before the
v2 run: subsequence → HANS subsequence, constituent → HANS constituent, hypernym → HANS lexical
overlap, hypothesis-only agreement → ANLI, plus the four v1 tests.

Role reversal is **barely applicable** to MNLI (5 valid tests from 1000 pairs): it needs one active
transitive root clause with two animate, non-pronominal arguments, and MNLI's long multi-clause
sentences almost never qualify (600-pair sample: 79% no such root clause, 11% inanimate argument,
10% pronoun). Its RQ3 score is therefore illustrative only. We report this
rather than relax the animacy constraint, which would produce swaps that violate selectional
restrictions ("a hot air balloon is flying this fellow").

## 7b. Acting on the diagnosis (RQ4)

RQ4 asks whether a shortcut the framework diagnoses can be trained away, and at what cost. MNLI
training data is split into three disjoint slices: A (fine-tuning data), B (sources for
counterfactuals) and C (the shortcut-only model).

* **Counterfactuals.** Every intervention is applied to slice B. Only candidates the full validator
  accepts are kept (rules, fluency, meaning, weighted judge ensemble), up to a cap per family. A
  HANS-style "non-entailment" label is a *set*, {neutral, contradiction}, and the loss is
  −log Σ p(allowed labels), so the model is never forced to pick one of the two.
* **Shortcut-only model.** A logistic regression on overlap rate, full overlap, contiguity, bigram
  overlap, negation (premise / hypothesis / hypothesis only), lengths and new-word count. The
  product-of-experts loss is cross-entropy on log_softmax(log p_model + log p_bias). Gradients then
  shrink on examples the shortcut already explains; at test time the model is used alone.
* **Arms.** baseline (no training), MNLI (control), CAD (a third of slice A replaced by
  counterfactuals) and PoE. Every trained arm uses the same number of examples, steps and
  hyper-parameters, for one epoch, with three seeds.
* **Evaluation.** Accuracy on full HANS (by heuristic and label), MNLI dev and ANLI R1. The
  diagnosis is re-run on the main study's test suites with the exhaustive policy. Each arm is
  compared with the control and with the original model by item-level paired bootstrap on
  seed-averaged correctness.
* **Reading the result.** A fix should raise HANS non-entailment accuracy *without* collapsing HANS
  entailment accuracy. A model that only learned to say "not entailed" more often would do the first
  and fail the second, so both are reported.

## 8. Metrics

Original accuracy; accuracy on accepted transformed tests; **matched accuracy drop** (paired
bootstrap over parents that have at least one evaluated test; MFT cases are excluded because
they are new items, not perturbations); invariance violation rate; directional failure rate;
failure discovery efficiency; attribution macro-F1 and per-class P/R/F1; Spearman ρ; and cost
(target queries, judge queries, generation attempts, wall-clock). Proportions carry Wilson 95%
intervals.

## 8b. v2 metrics

* **Contrast consistency** (Gardner et al., 2020): share of parent items for which the model is right on
  the original and on every accepted perturbation; also conditional on the original being right.
* **Calibration**: expected calibration error (10 equal-width bins, top-label confidence in the item's
  label space; for binary HANS items p(non-entailment) = p(neutral) + p(contradiction)) and Brier score,
  on original and on transformed items.
* **Effect sizes**: Cohen's h for each family's matched accuracy drop; Cohen's d_z for policy vs random.
* **Confidence shift**: mean drop in the probability of the originally predicted label after the edit.
* **Annotation artifacts**: a TF-IDF hypothesis-only classifier trained on 100k MNLI training pairs
  (evaluated on MNLI dev and ANLI R1); the competency-problem z-test of every frequent hypothesis word
  against the label prior (Bonferroni over words × labels); and a hypothesis-only probe of each trained
  target (premise blanked).

## 9. Limitations

* Behavioural failures do not reveal internal mechanisms, and nothing here detects training-data
  contamination.
* The judge is a fallible model; human review is required before claiming validation precision.
* Template-heavy HANS makes some families inapplicable; MNLI applicability is lower and
  reported per family.
* Synthetic ground truth is clean by design; attribution on real models is harder and needs
  human-labelled cases.
* RQ3 now has twelve neural models, but they are not independent draws: several share an architecture
  or training set. Intervals stay wide and the correlations remain exploratory.
* The judges are stronger and more diverse, but still models; on HANS the rules are exact and the
  judges' disagreement with them measures judge error, not rule error.
* Attribution methods (occlusion, IG) are themselves approximations and can be unfaithful; they add
  evidence, not proof of mechanism.
* Similar adaptive-testing work may exist under other names; novelty is not claimed without a
  systematic literature review.
