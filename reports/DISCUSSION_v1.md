# Benchmark Forensics — Discussion of Results

Numbers come from `reports/RESULTS.md` (full study: 1000 samples per dataset, 10 seeds, 5 BERT-family
models + 4 synthetic models). Every failure here is **behavioural evidence**: it shows how a model's
output responds to a controlled linguistic change, not what happens inside the model.

## 1. The benchmark score hides a syntactic blind spot

| Model | MNLI acc. | HANS lexical-overlap non-entailment acc. |
|---|---|---|
| bert-tiny | 60.0% | 0.0% |
| bert-medium | 76.0% | 0.8% |
| distilbert | 82.9% | 8.4% |

MNLI accuracy rises by 23 points across the model ladder, yet on HANS pairs where every hypothesis
word appears in the premise but the meaning differs ("The doctor paid the lawyer" ⇏ "The lawyer
paid the doctor"), all models are close to 0%. They predict *entailment* from **lexical overlap**
and ignore **argument structure** (who is the nsubj and who is the dobj). This replicates McCoy et
al. (2019) on a different model family.

Our interventions reproduce the same blind spot inside a single sample. Role reversal swaps the
`nsubj` and `dobj` subtrees found by the dependency parser, so word overlap stays at 100% while the
truth conditions change. On MNLI-derived tests every real model failed **100%** of the valid
role-reversal tests (RESULTS §6). That rate rests on only 5 MNLI pairs, so treat it as illustrative.
On HANS the same edit is applicable to 543 pairs and gives the largest directional failure rates.

## 2. Linguistic constraints decide what can be tested

Applicability differs sharply between template text (HANS) and natural text (MNLI):

| Family | HANS accepted | MNLI accepted | Why MNLI declines |
|---|---|---|---|
| role reversal | 543 / 1000 | 5 / 1000 | needs a single active transitive root clause with two **animate**, non-pronominal arguments |
| passivization | 784 | 34 | needs a simple S-V-O clause; declines under negation/quantifiers because voice change can move **scope** ("every student read a book") |
| negation | 496 | 191 | entailed pairs only; declines when a quantifier or modal makes the scope of *not* ambiguous |
| entity substitution | 979 | 98 | needs a PERSON entity (NER) or occupation noun shared by premise and hypothesis |
| distractor | 1000 | 989 | always applicable |

We kept the constraints instead of relaxing them. Without the animacy check the generator produced
"A hot air balloon is flying this fellow", which breaks the verb's **selectional restrictions**. A
model that rejects such a sentence is right, so counting it as a failure would be wrong.

## 3. Validation: what each signal can and cannot see

* **Re-parsing** (intended-edit check) is the decisive filter. A role-reversed sentence must re-parse
  with the swapped SVO triple and the same word multiset. A passive must contain `nsubjpass` + `agent`.
* **Sentence embeddings cannot validate meaning-changing edits.** MiniLM gives cosine 0.993 between
  "The doctor paid the lawyer." and "The lawyer paid the doctor." (0.990 for senator/students), and
  0.783 between "The judge saw the actor." and its negation — still above the 0.70 threshold a
  paraphrase check would use. Embeddings behave close to a bag of words for argument order and
  only weakly register negation, so we use cosine only where
  meaning must be *preserved* (passives) or must be *unrelated* (distractors).
* **The NLI judge shares the shortcut it is meant to police.** The independent DistilRoBERTa judge
  agreed with the role-reversal label rule on only 18 of 161 HANS pairs, because it too predicts
  entailment from overlap. Using it as a veto would silently delete the tests that expose the
  heuristic. The judge therefore only checks the edit itself (H vs H′: is the negation a real
  contradiction, is the passive a mutual-entailment paraphrase); the veto survives as the `strict` ablation.
* **Ablation:** without validation, 4.7–6.6% of HANS "failures" come from tests that full validation
  rejects (RESULTS §4). The cost is small because the generators are conservative, but it is not zero.

## 4. RQ1 — adaptive selection works where failure rates differ by family

On HANS, UCB finds **+81% to +98% more unique validated failures per query than random** at an
equal budget (all p < 0.001, 10 seeds). It also covers more samples: 74–89% of visited samples
yield a failure under UCB, against 45–65% under random. The bandit learns quickly that role
reversal and distractors break these models, while entity substitution rarely does.

On MNLI the gain shrinks to +0.4% to +5%. Here one family (distractor) supplies 86–98% of all
failures *and* is the only family applicable to almost every pair, so there is little for a bandit
to choose between. Adaptive testing pays off when there are several applicable families with
different failure rates.

The contextual bandit (LinUCB) matches UCB on real models. On the synthetic overlap model it is
clearly better (+65% vs +42%), because its context features include lexical overlap, which is
exactly that model's decision variable.

## 5. RQ2 — attributing a failure to a linguistic cause

| Attributor | macro-F1 |
|---|---|
| prediction flip only | 0.198 |
| linguistic rules | 0.434 |
| logistic regression, all features | **0.649** |
| − structural features (overlap, displacement, negation, bigrams) | 0.442 |
| − confidence features | 0.625 |

Structural linguistic features carry the attribution: removing them costs 0.21 F1, while removing
confidence features costs only 0.02. Knowing *which* edit was applied (the flip-only baseline) is
not enough. You also need to know what the edit did to overlap, argument positions and negation count.

Per-failure ground truth also turned up a finding about the synthetic models. The negation-cue model
handles negation *correctly*, so 0% of its failures come from its planted branch; all of them come
from its overlap fallback. The rules attribute these to "irrelevant context" instead of overlap.
That error is reported, not hidden.

## 6. RQ3 — do diagnostic scores predict held-out errors?

| Diagnostic → held-out | ρ | 95% CI | accuracy-only ρ |
|---|---|---|---|
| distractor → ANLI error | **0.74** | [0.09, 1.00] | −0.86 |
| role reversal → HANS overlap error | 0.30 | [−0.49, 0.88] | 0.24 |
| negation → ANLI error | −0.71 | [−0.96, 0.08] | −0.86 |
| passivization → HANS constituent error | −0.24 | [−0.82, 0.49] | 0.82 |

Only distractor sensitivity has an interval that excludes zero. It ranks models by ANLI error in a
direction that MNLI accuracy does not capture. The other tests are inconclusive with nine models. The
synthetic models dominate the ranking, and HANS error is at a ceiling (≈100%) for every BERT model, so
there is almost no variance to predict. These correlations are exploratory.

## 7. Limitations

* Small CPU models only. Larger models are known to reduce, but not remove, the overlap heuristic.
* MNLI role-reversal and passivization rates rest on few tests (5 and 34).
* Human review tooling exists (dashboard **Human review** tab, `research.cli review`), but no human
  labels have been collected yet, so the precision of automatic validation is not yet measured.
* Synthetic ground truth is clean by construction. Attribution on real models is harder.
