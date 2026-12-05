"""Deterministic validity checks: is the candidate well formed, and did the
intended edit actually happen? Each check re-parses the *output* text rather
than trusting the generator."""
from __future__ import annotations

from collections import Counter

from .. import nlp
from ..schemas import Candidate, Sample


def _changed_side(sample: Sample, cand: Candidate) -> tuple[str, str]:
    """(source sentence, edited sentence). A newly built MFT item is compared with the premise
    it was derived from, not with the unrelated original hypothesis."""
    if cand.edit.get("new_case"):
        src = sample.premise or ""
        return src, (cand.hypothesis or "") if cand.hypothesis != sample.premise else (cand.premise or "")
    if cand.hypothesis != sample.hypothesis:
        return sample.hypothesis or "", cand.hypothesis or ""
    return sample.premise or "", cand.premise or ""


def generic(sample: Sample, cand: Candidate) -> dict[str, bool]:
    before, after = _changed_side(sample, cand)
    words_after = nlp.words(after)
    return {
        "changed": (cand.premise, cand.hypothesis) != (sample.premise, sample.hypothesis),
        "non_empty": bool(after.strip()),
        "has_expected_label": cand.expected_label is not None,
        # distractors append fixed-length material, so short sentences legitimately triple
        "length_ratio_ok": cand.intervention in {"distractor", "constituent", "subsequence"}
        or 0.5 <= (len(after) / max(1, len(before))) <= 3.0,
        "no_repeated_word": all(a != b for a, b in zip(words_after, words_after[1:]))
        or any(a == b for a, b in zip(nlp.words(before), nlp.words(before)[1:])),
        "ends_with_punct": after.rstrip()[-1:] in {".", "!", "?", '"', "'"} or
        before.rstrip()[-1:] not in {".", "!", "?"},
    }


def intended_edit(sample: Sample, cand: Candidate) -> dict[str, bool]:
    """Intervention-specific post-conditions checked on the re-parsed output."""
    i = cand.intervention
    if i == "role_reversal":
        svo = nlp.main_svo(nlp.parse(cand.hypothesis or ""))
        want = tuple(cand.edit["reversed"])
        source = sample.premise if cand.variant == "premise_mft" else sample.hypothesis
        return {"reparse_svo_reversed": svo is not None and svo.triple() == want,
                # a pure permutation: no word may be lost or invented by the swap
                "same_word_multiset": Counter(nlp.words(source or "")) == Counter(nlp.words(cand.hypothesis or "")),
                "lexical_overlap_kept": nlp.lexical_overlap(cand.premise or "", cand.hypothesis or "") >= 0.99
                if cand.variant == "premise_mft" else True}
    if i == "negation":
        return {"one_negation_added": nlp.negation_count(cand.hypothesis or "")
                == nlp.negation_count(sample.hypothesis or "") + 1,
                "content_words_kept": set(nlp.content_lemmas(nlp.parse(sample.hypothesis or "")))
                <= set(nlp.content_lemmas(nlp.parse(cand.hypothesis or ""))) | {"not"}}
    if i == "distractor":
        d = cand.edit["distractor"]
        pair = set(nlp.content_lemmas(nlp.parse(sample.premise or ""))) | \
            set(nlp.content_lemmas(nlp.parse(sample.hypothesis or "")))
        return {"distractor_no_content_overlap": not (set(nlp.content_lemmas(nlp.parse(d))) & pair),
                "distractor_no_negation": nlp.negation_count(d) == 0 or "opposite" in d}
    if i == "entity_substitution":
        old, new = cand.edit["old"].lower(), cand.edit["new"].lower()
        txt = f"{cand.premise} {cand.hypothesis}".lower()
        return {"old_entity_removed": old not in nlp.words(txt),
                "new_entity_in_both": new in (cand.premise or "").lower() and new in (cand.hypothesis or "").lower()}
    if i == "passivization":
        doc = nlp.parse(cand.hypothesis or "")
        return {"reparse_is_passive": any(t.dep_ in {"nsubjpass", "auxpass"} for t in doc),
                "has_agent": any(t.dep_ == "agent" for t in doc),
                "content_lemmas_kept": set(nlp.content_lemmas(nlp.parse(sample.hypothesis or "")))
                <= set(nlp.content_lemmas(doc))}
    if i == "subsequence":
        hd = nlp.parse(cand.hypothesis or "")
        subj = [t for t in hd if t.dep_ in {"nsubj", "nsubjpass"} and t.head.dep_ == "ROOT"]
        return {"is_contiguous_subsequence": nlp.is_subsequence(cand.premise or "", cand.hypothesis or ""),
                "reparse_subject_is_modifier_noun": bool(subj) and
                subj[0].lemma_.lower() == nlp.parse(cand.edit["modifier_noun"])[0].lemma_.lower(),
                "hypothesis_shorter": len(nlp.words(cand.hypothesis or "")) < len(nlp.words(cand.premise or ""))}
    if i == "constituent":
        pd = nlp.parse(cand.premise or "")
        emb = nlp.lower_first(cand.edit["embedded"]).rstrip(".!?")
        out = {"operator_prefix": (cand.premise or "").startswith(cand.edit["operator"]),
               "embedded_clause_kept": emb in (cand.premise or ""),
               "reparse_has_clausal_complement": any(t.dep_ == "ccomp" for t in pd)}
        if cand.variant == "premise_mft":
            out["hypothesis_is_constituent"] = nlp.words(cand.hypothesis or "") == nlp.words(cand.edit["embedded"])
        return out
    if i == "hypernym":
        a = nlp.words(cand.premise or "")
        b = nlp.words(cand.hypothesis or "")
        i0 = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        j0 = next((k for k, (x, y) in enumerate(zip(a[::-1], b[::-1])) if x != y), 0)
        general = cand.hypothesis if cand.variant == "upward" else cand.premise
        return {"single_local_edit": a[:i0] == b[:i0] and a[len(a) - j0:] == b[len(b) - j0:]
                and i0 + j0 >= max(len(a), len(b)) - 4,
                "hypernym_present": cand.edit["hypernym"].lower() in (general or "").lower()}
    return {}
