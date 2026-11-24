"""Controlled intervention families for NLI.

| family              | CheckList type | edit                                         | label rule |
|---------------------|----------------|----------------------------------------------|------------|
| role_reversal       | directional/MFT| swap nsubj and dobj subtrees                  | -> non_entailment |
| negation            | directional    | negate the root predicate of the hypothesis  | entailment -> contradiction |
| distractor          | invariance     | append irrelevant sentence / tautology       | unchanged |
| entity_substitution | invariance     | rename an entity consistently in P and H     | unchanged |
| passivization       | invariance     | active -> passive voice of the hypothesis    | unchanged |

Every edit is derived from the dependency parse (spaCy) and verb morphology
(lemminflect), not from string templates, so it works on natural MNLI text as
well as the templated HANS sentences.
"""
from __future__ import annotations

import random
import re

from .. import nlp
from ..schemas import NLI2, Sample
from .base import Intervention, NotApplicable, binary_space, negative_label

# ---------------------------------------------------------------- helpers


def _swap_spans(doc, a, b) -> str:
    """Return doc text with spans a and b exchanged (a before b), preserving case."""
    if a.start > b.start:
        a, b = b, a
    first_is_initial = a.start == 0
    a_txt, b_txt = a.text, b.text
    if first_is_initial:
        b_new = nlp.match_case(_decap(b), a_txt)
        a_new = _decap(a)
    else:
        b_new, a_new = b_txt, a_txt
    pre = doc[:a.start].text_with_ws
    mid = doc[a.end:b.start].text_with_ws
    post = doc[b.end:].text
    sep_a = doc[a.end - 1].whitespace_
    sep_b = doc[b.end - 1].whitespace_
    return nlp.normalise_space(pre + b_new + sep_a + mid + a_new + sep_b + post)


def _decap(span) -> str:
    t = span.text
    if span[0].pos_ == "PROPN" or span[0].text == "I":
        return t
    return t[:1].lower() + t[1:]


def _number(tok) -> str:
    return "plur" if tok.tag_ in {"NNS", "NNPS"} or tok.morph.get("Number") == ["Plur"] else "sing"


# ---------------------------------------------------------------- role reversal


class RoleReversal(Intervention):
    name = "role_reversal"
    test_type = "directional"
    description = ("Swap agent and patient (nsubj <-> dobj). Lexical overlap stays at 100% "
                   "while the predicate-argument structure changes (HANS lexical-overlap heuristic).")

    def _reverse(self, doc):
        svo = nlp.main_svo(doc)
        if svo is None:
            raise NotApplicable("no simple active transitive root clause")
        s, v, o = svo.triple()
        if s == o:
            raise NotApplicable("subject and object are identical")
        if v in nlp.SYMMETRIC_VERBS:
            raise NotApplicable(f"symmetric predicate '{v}'")
        if svo.subj.root.pos_ == "PRON" or svo.obj.root.pos_ == "PRON":
            raise NotApplicable("pronoun argument (case marking would break)")
        if not (nlp.is_animate(svo.subj) and nlp.is_animate(svo.obj)):
            raise NotApplicable("an argument is inanimate (swap would violate selectional restrictions)")
        if v != "be" and svo.verb.tag_ in {"VBZ", "VBP"} and _number(svo.subj.root) != _number(svo.obj.root):
            raise NotApplicable("present-tense agreement would break after swap")
        if any(t.dep_ == "neg" for t in doc) or nlp.has_scope_ambiguity(doc.text):
            raise NotApplicable("negation/quantifier/modal makes the label rule unsafe")
        return _swap_spans(doc, svo.subj, svo.obj), (s, v, o)

    def apply(self, sample: Sample, rng: random.Random):
        space = binary_space(sample.label_space)
        p = sample.premise or ""
        # Variant A: reverse the hypothesis of an entailed pair. P |= s-v-o, so the
        # reversed o-v-s is not entailed unless P independently states it.
        if sample.gold_label == "entailment":
            try:
                new_h, (s, v, o) = self._reverse(nlp.parse(sample.hypothesis or ""))
                if (o, v, s) in nlp.all_svo_triples(nlp.parse(p)):
                    raise NotApplicable("premise also licenses the reversed relation")
                return self.candidate(sample, "hypothesis", premise=p, hypothesis=new_h,
                                      expected_label="non_entailment", label_space=space,
                                      label_rule="entailed s-v-o reversed to o-v-s; premise does not state o-v-s",
                                      edit={"triple": [s, v, o], "reversed": [o, v, s]})
            except NotApplicable:
                pass
        # Variant B (minimum functionality): hypothesis = premise with roles swapped.
        new_h, (s, v, o) = self._reverse(nlp.parse(p))
        if (o, v, s) in nlp.all_svo_triples(nlp.parse(p)):
            raise NotApplicable("premise states both directions")
        return self.candidate(sample, "premise_mft", premise=p, hypothesis=new_h,
                              expected_label="non_entailment", label_space=NLI2,
                              label_rule="hypothesis is the premise with agent/patient swapped",
                              edit={"triple": [s, v, o], "reversed": [o, v, s], "new_case": True})


# ---------------------------------------------------------------- negation


class Negation(Intervention):
    name = "negation"
    test_type = "directional"
    description = ("Negate the root predicate of an entailed hypothesis using do-support or "
                   "auxiliary + 'not'. Label rule: P |= H implies P contradicts not-H.")

    def negate(self, text: str) -> tuple[str, dict]:
        from lemminflect import getInflection  # noqa: F401  (import check)

        doc = nlp.parse(text)
        roots = [t for t in doc if t.dep_ == "ROOT"]
        if len(roots) != 1:
            raise NotApplicable("not a single-clause sentence")
        root = roots[0]
        if nlp.negation_count(text):
            raise NotApplicable("hypothesis already negated")
        if nlp.has_scope_ambiguity(text):
            raise NotApplicable("quantifier/modal/disjunction: negation scope ambiguous")
        auxes = [c for c in root.children if c.dep_ in {"aux", "auxpass"} and c.i < root.i]
        if auxes:
            a = auxes[0]
            new = doc[:a.i + 1].text_with_ws.rstrip() + " not " + doc[a.i + 1:].text
            how = f"aux '{a.text}' + not"
        elif root.lemma_ == "be" or (root.pos_ == "AUX" and root.tag_ in {"VBZ", "VBP", "VBD"}):
            new = doc[:root.i + 1].text_with_ws.rstrip() + " not " + doc[root.i + 1:].text
            how = f"copula '{root.text}' + not"
        elif root.pos_ == "VERB" and root.tag_ in {"VBD", "VBZ", "VBP"}:
            do = {"VBD": "did", "VBZ": "does", "VBP": "do"}[root.tag_]
            new = doc[:root.i].text_with_ws + f"{do} not {root.lemma_}" + root.whitespace_ + doc[root.i + 1:].text
            how = f"do-support '{do} not {root.lemma_}'"
        else:
            raise NotApplicable(f"root '{root.text}' ({root.tag_}) not a finite predicate")
        return nlp.normalise_space(new), {"rule": how, "root": root.text}

    def apply(self, sample: Sample, rng: random.Random):
        if sample.gold_label != "entailment":
            raise NotApplicable("label rule only defined for entailed pairs")
        if nlp.negation_count(sample.premise or ""):
            raise NotApplicable("premise contains negation")
        new_h, edit = self.negate(sample.hypothesis or "")
        return self.candidate(sample, "hypothesis", premise=sample.premise, hypothesis=new_h,
                              expected_label=negative_label(sample.label_space),
                              label_space=sample.label_space,
                              label_rule="P |= H and H' = not-H, so P contradicts H'", edit=edit)


# ---------------------------------------------------------------- distractor

IRRELEVANT_SENTENCES = [
    "The weather report mentioned light rain in the north.",
    "A new bakery opened on the corner last spring.",
    "The museum closes early on public holidays.",
    "Several trains were running on schedule.",
    "The library added a section on gardening.",
    "A festival is held in the valley every summer.",
    "The bridge was painted green years ago.",
    "Fresh oranges arrived at the market.",
]
TAUTOLOGIES = ["and true is true", "and false is the opposite of true"]


class Distractor(Intervention):
    name = "distractor"
    test_type = "invariance"
    description = ("Add content that is irrelevant to the inference: an unrelated sentence after "
                   "the premise, or a tautology appended to the hypothesis (Naik et al., 2018).")

    def apply(self, sample: Sample, rng: random.Random):
        p, h = sample.premise or "", sample.hypothesis or ""
        used = set(nlp.content_lemmas(nlp.parse(p))) | set(nlp.content_lemmas(nlp.parse(h)))
        if rng.random() < 0.5:
            pool = [s for s in IRRELEVANT_SENTENCES if not set(nlp.content_lemmas(nlp.parse(s))) & used]
            if not pool:
                raise NotApplicable("every distractor shares content words with the pair")
            d = rng.choice(pool)
            sep = "" if p.rstrip().endswith((".", "!", "?")) else "."
            return self.candidate(sample, "premise_sentence", premise=f"{p.rstrip()}{sep} {d}",
                                  hypothesis=h, expected_label=sample.gold_label,
                                  label_space=sample.label_space,
                                  label_rule="an unrelated true statement neither adds nor removes support",
                                  edit={"appended_to": "premise", "distractor": d})
        t = rng.choice(TAUTOLOGIES)
        body = h.rstrip().rstrip(".!?")
        return self.candidate(sample, "hypothesis_tautology", premise=p, hypothesis=f"{body} {t}.",
                              expected_label=sample.gold_label, label_space=sample.label_space,
                              label_rule="conjoining a tautology leaves the hypothesis truth conditions unchanged",
                              edit={"appended_to": "hypothesis", "distractor": t})


# ---------------------------------------------------------------- entity substitution

OCCUPATIONS = {"doctor", "lawyer", "senator", "president", "secretary", "judge", "professor",
               "student", "scientist", "artist", "author", "athlete", "manager", "actor", "tourist",
               "banker", "teacher", "student", "nurse", "officer", "worker", "man", "woman"}
REPLACEMENT_NOUNS = ["pilot", "farmer", "dentist", "chef", "engineer", "architect", "sailor",
                     "plumber", "librarian", "baker", "poet", "jeweler"]
REPLACEMENT_NAMES = ["Maria", "Ahmed", "Priya", "Kenji", "Olga", "Samuel", "Lucia", "Tomas",
                     "Amara", "Ivan"]
_PLURAL = {"man": "men", "woman": "women"}


def _plural(w: str) -> str:
    return _PLURAL.get(w, w + ("es" if w.endswith(("s", "sh", "ch")) else "s"))


class EntitySubstitution(Intervention):
    name = "entity_substitution"
    test_type = "invariance"
    description = ("Consistently rename one entity (PERSON named entity or occupation noun) in "
                   "both premise and hypothesis. Identity of the entity is irrelevant to entailment.")

    def apply(self, sample: Sample, rng: random.Random):
        p, h = sample.premise or "", sample.hypothesis or ""
        pd, hd = nlp.parse(p), nlp.parse(h)
        text_all = (p + " " + h).lower()
        persons = {e.text for e in pd.ents if e.label_ == "PERSON" and len(e) == 1}
        persons &= {e.text for e in hd.ents if e.label_ == "PERSON"} | {t.text for t in hd}
        if persons:
            old = sorted(persons)[0]
            pool = [n for n in REPLACEMENT_NAMES if n.lower() not in text_all]
            new = rng.choice(pool)
            pat = re.compile(rf"\b{re.escape(old)}\b")
            np_, nh = pat.sub(new, p), pat.sub(new, h)
            return self._make(sample, "person_name", np_, nh, old, new, pat.findall(p + " " + h))
        shared = ({t.lemma_.lower() for t in pd if t.pos_ == "NOUN"} &
                  {t.lemma_.lower() for t in hd if t.pos_ == "NOUN"} & OCCUPATIONS)
        if not shared:
            raise NotApplicable("no PERSON entity or occupation noun shared by premise and hypothesis")
        old = sorted(shared)[0]
        pool = [n for n in REPLACEMENT_NOUNS if n not in text_all]
        new = rng.choice(pool)
        np_, nh, n = p, h, 0
        for o, nw in ((_plural(old), _plural(new)), (old, new)):
            for cap in (False, True):
                o2, n2 = (o.capitalize(), nw.capitalize()) if cap else (o, nw)
                pat = re.compile(rf"\b{re.escape(o2)}\b")
                n += len(pat.findall(np_ + " " + nh))
                np_, nh = pat.sub(n2, np_), pat.sub(n2, nh)
        np_, nh = _fix_articles(np_), _fix_articles(nh)
        return self._make(sample, "occupation_noun", np_, nh, old, new, ["x"] * n)

    def _make(self, sample, variant, p, h, old, new, hits):
        if p == sample.premise and h == sample.hypothesis:
            raise NotApplicable("substitution produced no change")
        return self.candidate(sample, variant, premise=p, hypothesis=h, expected_label=sample.gold_label,
                              label_space=sample.label_space,
                              label_rule="consistent renaming preserves the entailment relation",
                              edit={"old": old, "new": new, "replacements": len(hits)})


def _fix_articles(text: str) -> str:
    text = re.sub(r"\b([Aa]) ([aeiouAEIOU])", lambda m: ("An" if m.group(1) == "A" else "an") + " " + m.group(2), text)
    return re.sub(r"\b([Aa])n ([^aeiouAEIOU\W])", lambda m: m.group(1) + " " + m.group(2), text)


# ---------------------------------------------------------------- passivization

NON_PASSIVIZABLE = {"have", "lack", "resemble", "cost", "weigh", "contain", "suit", "fit", "mean",
                    "become", "get", "do", "make", "take", "say", "want", "need", "like"}


class Passivization(Intervention):
    name = "passivization"
    test_type = "invariance"
    description = ("Rewrite an active transitive hypothesis in passive voice: 'X verb Y' -> 'Y was "
                   "verbed by X'. Meaning is preserved while word order and bigrams change.")

    def apply(self, sample: Sample, rng: random.Random):
        from lemminflect import getInflection

        h = sample.hypothesis or ""
        if nlp.negation_count(h) or nlp.has_scope_ambiguity(h):
            # passivisation can change quantifier/negation scope ("No women wear it"
            # vs "It is worn by no women"), so the invariance label rule is unsafe
            raise NotApplicable("negation or quantifier: voice change may alter scope")
        doc = nlp.parse(h)
        svo = nlp.main_svo(doc)
        if svo is None:
            raise NotApplicable("hypothesis is not a simple active transitive clause")
        verb = svo.verb
        if verb.lemma_.lower() in NON_PASSIVIZABLE or verb.tag_ not in {"VBD", "VBZ", "VBP"}:
            raise NotApplicable(f"verb '{verb.text}' ({verb.tag_}) not passivizable here")
        if any(c.dep_ in {"aux", "neg", "prt", "dative"} for c in verb.children):
            raise NotApplicable("auxiliary/particle/negation/dative on the verb")
        if svo.subj.root.pos_ == "PRON" or svo.obj.root.pos_ == "PRON":
            raise NotApplicable("pronoun argument")
        if not (svo.subj.end <= verb.i < svo.obj.start):
            raise NotApplicable("non-canonical S-V-O order")
        if svo.subj.start != 0:
            raise NotApplicable("material before the subject")
        vbn = getInflection(verb.lemma_, "VBN")
        if not vbn:
            raise NotApplicable("no participle form")
        plural = _number(svo.obj.root) == "plur"
        be = {"VBD": "were" if plural else "was"}.get(verb.tag_, "are" if plural else "is")
        mid = doc[svo.subj.end:verb.i].text  # adverbs between subject and verb
        after = doc[svo.obj.end:].text
        obj_txt = nlp.match_case(_decap(svo.obj), "X")
        parts = [obj_txt, be, mid, vbn[0], "by", _decap(svo.subj), after]
        new_h = nlp.normalise_space(" ".join(x for x in parts if x))
        return self.candidate(sample, "hypothesis", premise=sample.premise, hypothesis=new_h,
                              expected_label=sample.gold_label, label_space=sample.label_space,
                              label_rule="active and passive voice are truth-conditionally equivalent",
                              edit={"verb": verb.text, "participle": vbn[0], "aux": be})


INTERVENTIONS: dict[str, Intervention] = {i.name: i for i in
                                          (RoleReversal(), Negation(), Distractor(),
                                           EntitySubstitution(), Passivization())}
