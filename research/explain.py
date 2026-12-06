"""Plain-language explanations of single predictions, for the dashboard.

Two complementary views of *why* a model gave an answer:

* **Word reliance** (leave-one-word-out occlusion; Li, Monroe & Jurafsky, 2016): remove one
  word, ask the model again, and measure how much its confidence in the answer it gave
  drops. Words whose removal hurts most are the ones the answer leaned on. Model-agnostic,
  so it works for every target, fine-tuned and synthetic model.
* **Shortcut check**: the surface cues present in the pair (word overlap, contiguity,
  negation, extra words) and what a model relying only on each cue would answer. Comparing
  that with the model's answer and the correct answer shows whether the shortcut could
  explain the behaviour.

Both are evidence about behaviour, not proof of the model's internal mechanism; the text
returned here says so where it matters.
"""
from __future__ import annotations

from .diagnosis.saliency import GROUPS, group_shares, occlusion
from .debias.bias import NEG, _contiguous, _toks

_FUNCTION = {"the", "a", "an", "of", "to", "and", "is", "was", "by", "in", "on", "that"}

GROUP_PLAIN = {
    "overlap": "words that appear in both sentences",
    "hyp_new": "words found only in the hypothesis",
    "prem_new": "extra words found only in the premise",
    "negation": "negation words such as 'not' or 'never'",
}


def shortcut_check(premise: str, hypothesis: str) -> dict:
    """Surface cues in the pair, each with what a cue-only model would answer, in plain words."""
    p, h = _toks(premise), _toks(hypothesis)
    ps = set(p)
    shared = [w for w in dict.fromkeys(h) if w in ps and w not in _FUNCTION]
    new = [w for w in dict.fromkeys(h) if w not in ps]
    rate = sum(w in ps for w in h) / len(h) if h else 0.0
    contiguous = _contiguous(h, p)
    neg_h, neg_p = [w for w in h if w in NEG], [w for w in p if w in NEG]
    cues = [
        {"cue": "word_overlap", "name": "Word-overlap shortcut", "present": rate == 1.0,
         "fact": (f"Every word of the hypothesis appears in the premise ({', '.join(shared)})." if rate == 1.0 else
                  f"{round(rate * 100)}% of the hypothesis words appear in the premise"
                  + (f"; new words: {', '.join(new[:6])}." if new else ".")),
         "would_say": "entailment" if rate == 1.0 else None,
         "why": "A model using this shortcut assumes that if all the words are already there, the meaning must be too."},
        {"cue": "subsequence", "name": "Subsequence shortcut", "present": contiguous and len(h) < len(p),
         "fact": ("The hypothesis is a word-for-word piece cut out of the premise." if contiguous and len(h) < len(p)
                  else "The hypothesis is not a word-for-word piece of the premise."),
         "would_say": "entailment" if contiguous and len(h) < len(p) else None,
         "why": "A model using this shortcut assumes any chunk copied from the premise must be true."},
        {"cue": "negation", "name": "Negation shortcut", "present": bool(neg_h) and not neg_p,
         "fact": (f"The hypothesis contains '{neg_h[0]}' and the premise has no negation." if neg_h and not neg_p else
                  "Both sentences contain negation." if neg_h and neg_p else "The hypothesis has no negation word."),
         "would_say": "contradiction" if neg_h and not neg_p else None,
         "why": "A model using this shortcut treats words like 'not' as a sign of contradiction, whatever the meaning."},
    ]
    return {"overlap_rate": rate, "shared_words": shared, "new_words": new, "cues": cues}


def explain_prediction(model, premise: str, hypothesis: str, label: str | None = None) -> dict:
    """Word reliance for the model's answer (or `label`), plus group shares and a plain summary."""
    items = occlusion(model, premise or "", hypothesis or "", label)
    shares = group_shares(items)
    total = sum(a for *_, a in items if a > 0) or 1.0
    words = [{"side": s, "word": w, "weight": float(a), "share": float(max(a, 0.0) / total)} for s, w, a in items]
    top, seen = [], set()
    for x in sorted((x for x in words if x["weight"] > 0.005), key=lambda x: -x["weight"]):
        if x["word"].lower() not in seen:
            seen.add(x["word"].lower())
            top.append(x)
    top = top[:4]
    main = max(GROUPS, key=lambda g: shares[g]) if any(shares.values()) else None
    return {"words": words, "groups": shares, "top_words": [x["word"] for x in top],
            "main_group": main, "main_group_plain": GROUP_PLAIN.get(main) if main else None,
            "max_drop": max((x["weight"] for x in words), default=0.0)}


def why_sentence(model_name: str, answer: str, correct: bool, exp: dict, check: dict) -> str:
    """One or two plain sentences: what the answer leaned on, and whether a shortcut fits."""
    if not exp["top_words"]:
        lean = "No single word changes its answer much when removed, so the answer rests on the sentence as a whole."
    else:
        lean = (f"Its answer leans most on {', '.join(repr(w) for w in exp['top_words'][:3])}; "
                f"{round(exp['groups'][exp['main_group']] * 100)}% of the reliance is on {exp['main_group_plain']}.")
    fits = [c for c in check["cues"] if c["present"] and c["would_say"] and _same(c["would_say"], answer)]
    if fits and not correct:
        tail = f" That matches the {fits[0]['name'].lower()}: {fits[0]['why'].lower()}"
    elif fits and correct:
        tail = (f" The {fits[0]['name'].lower()} would give the same answer here, so being right on this pair alone "
                "does not show the model understood it; the edits below test that.")
    else:
        tail = ""
    return f"{model_name} answered {answer.replace('_', ' ')}{'' if correct else ' (wrong)'}. {lean}{tail}"


def _same(would_say: str, answer: str) -> bool:
    """Does a cue's answer match the model's? 'non_entailment' (HANS) counts as matching neutral/contradiction."""
    return would_say == answer or (would_say != "entailment" and answer == "non_entailment")
