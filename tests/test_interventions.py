import pytest

from research import nlp
from research.interventions import INTERVENTIONS
from research.schemas import NLI2, NLI3, Sample
from research.validation import Validator


def S(p, h, gold="entailment", space=NLI2, sid="t"):
    return Sample(sample_id=sid, task="nli", dataset="test", dataset_version="0", split="test",
                  gold_label=gold, label_space=space, premise=p, hypothesis=h)


def gen(name, s):
    return INTERVENTIONS[name].generate(s, seed=0)


# ---------------------------------------------------------------- role reversal

def test_role_reversal_hypothesis_variant():
    c, why = gen("role_reversal", S("The doctor examined the patient.", "The doctor examined the patient."))
    assert why is None
    assert c.hypothesis == "The patient examined the doctor."
    assert c.expected_label == "non_entailment"
    assert c.edit["reversed"] == ["patient", "examine", "doctor"]


def test_role_reversal_mft_for_non_entailed_pair():
    c, why = gen("role_reversal", S("The lawyer called the senator.", "The senator slept.", gold="non_entailment"))
    assert c.variant == "premise_mft"
    assert c.hypothesis == "The senator called the lawyer."


def test_role_reversal_keeps_modifiers_with_their_nouns():
    c, _ = gen("role_reversal", S("The old doctor examined the young patient.", "The old doctor examined the young patient."))
    assert c.hypothesis == "The young patient examined the old doctor."


def test_role_reversal_rejects_symmetric_verbs():
    c, why = gen("role_reversal", S("The doctor met the lawyer.", "The doctor met the lawyer."))
    assert c is None and "symmetric" in why


def test_role_reversal_rejects_negated_premise():
    c, why = gen("role_reversal", S("The doctor did not see the lawyer.", "The doctor saw someone.", gold="non_entailment"))
    assert c is None


# ---------------------------------------------------------------- negation

@pytest.mark.parametrize("h,expected", [
    ("The doctor examined the patient.", "The doctor did not examine the patient."),
    ("The doctor examines the patient.", "The doctor does not examine the patient."),
    ("The doctors examine the patient.", "The doctors do not examine the patient."),
    ("The doctor is tired.", "The doctor is not tired."),
    ("The doctor was examining the patient.", "The doctor was not examining the patient."),
])
def test_negation_morphology(h, expected):
    c, why = gen("negation", S("Premise.", h, space=NLI3))
    assert why is None, why
    assert c.hypothesis == expected
    assert c.expected_label == "contradiction"


def test_negation_binary_space_label():
    c, _ = gen("negation", S("The doctor examined the patient.", "The doctor examined the patient."))
    assert c.expected_label == "non_entailment"


def test_negation_only_for_entailment():
    c, why = gen("negation", S("A.", "The doctor slept.", gold="non_entailment"))
    assert c is None and "entailed" in why


def test_negation_rejects_quantifier_scope():
    c, why = gen("negation", S("All doctors slept.", "Some doctors slept.", space=NLI3))
    assert c is None and "scope" in why


# ---------------------------------------------------------------- distractor / entity / passive

def test_distractor_preserves_label_and_has_no_overlap():
    s = S("The doctor examined the patient.", "The doctor examined someone.")
    c, _ = gen("distractor", s)
    assert c.expected_label == "entailment" and c.test_type == "invariance"
    d = c.edit["distractor"]
    assert not set(nlp.content_lemmas(nlp.parse(d))) & set(nlp.content_lemmas(nlp.parse(s.premise + " " + s.hypothesis)))


def test_entity_substitution_occupation_consistent():
    c, why = gen("entity_substitution", S("The doctor near the lawyer danced.", "The doctor danced."))
    assert why is None
    old, new = c.edit["old"], c.edit["new"]
    assert old not in c.premise.lower() and new in c.premise.lower() and new in c.hypothesis.lower()


def test_entity_substitution_person_name():
    c, _ = gen("entity_substitution", S("John bought a car yesterday.", "John bought a car.", space=NLI3))
    assert "John" not in c.premise and "John" not in c.hypothesis
    assert c.edit["new"] in c.premise and c.edit["new"] in c.hypothesis


@pytest.mark.parametrize("h,expected", [
    ("The doctor examined the patient.", "The patient was examined by the doctor."),
    ("The doctors examined the patients.", "The patients were examined by the doctors."),
    ("The artist painted the house in the morning.", "The house was painted by the artist in the morning."),
])
def test_passivization(h, expected):
    c, why = gen("passivization", S("P.", h, space=NLI3))
    assert why is None, why
    assert c.hypothesis == expected
    assert c.expected_label == "entailment"


# ---------------------------------------------------------------- rule validation

def test_rules_only_validation_accepts_good_and_rejects_bad():
    v = Validator("rules_only")
    s = S("The doctor examined the patient.", "The doctor examined the patient.")
    c, _ = gen("role_reversal", s)
    assert v.validate(s, c).state == "accepted"
    c.hypothesis = "The doctor examined the patient."          # edit did not happen
    c.candidate_id += "x"
    r = v.validate(s, c)
    assert r.state == "rejected" and "changed" in r.reasons


def test_heuristic_features():
    assert nlp.lexical_overlap("The doctor examined the patient.", "The patient examined the doctor.") == 1.0
    assert nlp.is_subsequence("The doctor near the actor danced.", "The actor danced.")
    assert nlp.syntactic_displacement("The doctor examined the patient.", "The patient examined the doctor.") == 1.0
