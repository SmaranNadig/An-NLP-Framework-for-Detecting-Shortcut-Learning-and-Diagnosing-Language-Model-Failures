"""Plain-language explanations: shortcut check and word reliance."""
from research.explain import explain_prediction, shortcut_check, why_sentence
from research.models.registry import get_model


def test_shortcut_check_flags_overlap_and_subsequence():
    c = {x["cue"]: x for x in shortcut_check("The doctor near the lawyer saw the actor.", "The lawyer saw the actor.")["cues"]}
    assert c["word_overlap"]["present"] and c["word_overlap"]["would_say"] == "entailment"
    assert c["subsequence"]["present"]
    assert not c["negation"]["present"]


def test_shortcut_check_negation_and_partial_overlap():
    r = shortcut_check("The judge saw the actor.", "The judge did not see the actor.")
    c = {x["cue"]: x for x in r["cues"]}
    assert c["negation"]["present"] and c["negation"]["would_say"] == "contradiction"
    assert not c["word_overlap"]["present"] and r["overlap_rate"] < 1


def test_overlap_model_reliance_is_on_shared_words():
    """The synthetic overlap model's decision can only depend on shared words, so the
    explanation must put (nearly) all reliance on the overlap group."""
    m = get_model("synthetic-lexical_overlap")
    e = explain_prediction(m, "The doctor near the lawyer saw the actor.", "The lawyer saw the actor.")
    assert e["main_group"] == "overlap" and e["groups"]["overlap"] > 0.9
    assert len(e["top_words"]) == len({w.lower() for w in e["top_words"]})   # no duplicates
    s = why_sentence("m", "entailment", False, e, shortcut_check("The doctor near the lawyer saw the actor.", "The lawyer saw the actor."))
    assert "(wrong)" in s and "word-overlap shortcut" in s
