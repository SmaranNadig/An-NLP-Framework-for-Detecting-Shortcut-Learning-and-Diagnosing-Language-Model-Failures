"""Shared linguistic analysis: tokenisation, lemmas, dependency structure.

Everything that needs a parse goes through here so that one spaCy pipeline is
loaded once and its version is recorded with the experiment.

NLP concepts implemented here
-----------------------------
* Lexical overlap (McCoy et al., 2019): fraction of hypothesis content lemmas
  found in the premise, plus the HANS "full overlap" condition.
* Subsequence heuristic: hypothesis is a contiguous token subsequence of the premise.
* Dependency-based predicate-argument extraction: (nsubj, verb, dobj) triples,
  used for role reversal and for the "syntactic displacement" diagnostic feature.
* Negation cues and their syntactic attachment (dep = "neg").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import spacy
from spacy.tokens import Doc, Span, Token

NEGATION_CUES = {"not", "n't", "no", "never", "nobody", "nothing", "none", "nowhere",
                 "neither", "nor", "without", "cannot"}
QUANTIFIERS_AND_MODALS = {"some", "all", "every", "each", "any", "most", "few", "many",
                          "might", "may", "could", "would", "should", "must", "or",
                          "if", "unless", "perhaps", "maybe", "probably"}
# Verbs whose subject/object swap preserves truth ("A met B" <=> "B met A").
SYMMETRIC_VERBS = {"meet", "marry", "date", "resemble", "match", "equal", "join",
                   "fight", "kiss", "hug", "contact", "befriend", "accompany", "battle",
                   "face", "play", "encounter", "touch"}

# Animacy lexicon for role reversal: swapping agent and patient only yields a
# plausible, label-controlled sentence when both arguments can fill either role
# (selectional restrictions). Covers HANS's noun inventory plus common human nouns.
ANIMATE_NOUNS = {
    "actor", "artist", "athlete", "author", "banker", "doctor", "judge", "lawyer", "manager",
    "president", "professor", "scientist", "secretary", "senator", "student", "tourist",
    "man", "woman", "boy", "girl", "child", "kid", "person", "people", "friend", "mother", "father",
    "parent", "son", "daughter", "brother", "sister", "wife", "husband", "teacher", "nurse",
    "officer", "worker", "employee", "boss", "customer", "client", "patient", "player", "coach",
    "soldier", "police", "policeman", "guard", "driver", "pilot", "farmer", "chef", "engineer",
    "neighbor", "neighbour", "stranger", "guest", "visitor", "leader", "king", "queen", "member",
    "official", "reporter", "writer", "singer", "dancer", "waiter", "waitress", "baby", "adult",
    "lady", "gentleman", "dog", "cat", "horse", "animal", "team", "group", "crowd", "family",
    "poet", "dentist", "architect", "sailor", "plumber", "librarian", "baker", "jeweler",
}


def is_animate(span: Span) -> bool:
    root = span.root
    if root.pos_ == "PROPN":
        return any(e.label_ in {"PERSON", "NORP", "ORG"} for e in span.ents)
    return root.lemma_.lower() in ANIMATE_NOUNS


@lru_cache(maxsize=1)
def nlp() -> spacy.language.Language:
    return spacy.load("en_core_web_sm")


@lru_cache(maxsize=50_000)
def parse(text: str) -> Doc:
    return nlp()(text)


def content_lemmas(doc: Doc) -> list[str]:
    """Content-word lemmas. The stop-word test is applied to the *lemma*: spaCy's
    token.is_stop depends on the surface form ('call' is a stop word, 'called' is
    not), which would make inflection changes look like content changes."""
    stop = nlp().Defaults.stop_words
    return [t.lemma_.lower() for t in doc
            if not (t.is_punct or t.is_space) and t.lemma_.lower() not in stop and t.lower_ not in stop]


def all_lemmas(doc: Doc) -> list[str]:
    return [t.lemma_.lower() for t in doc if not (t.is_punct or t.is_space)]


def lexical_overlap(premise: str, hypothesis: str) -> float:
    """Share of hypothesis word lemmas (incl. function words) that occur in the premise."""
    p, h = set(all_lemmas(parse(premise))), all_lemmas(parse(hypothesis))
    return sum(w in p for w in h) / len(h) if h else 0.0


def content_overlap(premise: str, hypothesis: str) -> float:
    p, h = set(content_lemmas(parse(premise))), content_lemmas(parse(hypothesis))
    return sum(w in p for w in h) / len(h) if h else 0.0


def words(text: str) -> list[str]:
    return [t.lower_ for t in parse(text) if not (t.is_punct or t.is_space)]


def is_subsequence(premise: str, hypothesis: str) -> bool:
    """HANS subsequence heuristic: hypothesis words appear contiguously in the premise."""
    p, h = words(premise), words(hypothesis)
    n = len(h)
    return n > 0 and any(p[i:i + n] == h for i in range(len(p) - n + 1))


def negation_count(text: str) -> int:
    doc = parse(text)
    return sum(1 for t in doc if t.dep_ == "neg" or t.lower_ in NEGATION_CUES)


def has_scope_ambiguity(text: str) -> bool:
    """Quantifiers, modals and disjunction make negation's truth effect unpredictable."""
    return any(t.lower_ in QUANTIFIERS_AND_MODALS for t in parse(text))


@dataclass
class SVO:
    subj: Span
    verb: Token
    obj: Span
    passive: bool

    def triple(self) -> tuple[str, str, str]:
        return (head_lemma(self.subj), self.verb.lemma_.lower(), head_lemma(self.obj))


def head_lemma(span: Span) -> str:
    return span.root.lemma_.lower()


def _subtree_span(tok: Token) -> Span:
    sub = list(tok.subtree)
    return tok.doc[sub[0].i: sub[-1].i + 1]


def main_svo(doc: Doc) -> SVO | None:
    """Return the root clause's (subject, verb, direct object) if it is a simple
    active transitive clause; None otherwise (passives, copulas, clausal objects)."""
    roots = [t for t in doc if t.dep_ == "ROOT"]
    if len(roots) != 1:
        return None
    verb = roots[0]
    if verb.pos_ not in {"VERB", "AUX"} or verb.lemma_ == "be":
        return None
    subj = [c for c in verb.children if c.dep_ == "nsubj"]
    obj = [c for c in verb.children if c.dep_ == "dobj"]
    passive = any(c.dep_ in {"nsubjpass", "auxpass"} for c in verb.children)
    if len(subj) != 1 or len(obj) != 1 or passive:
        return None
    if subj[0].pos_ not in {"NOUN", "PROPN", "PRON"} or obj[0].pos_ not in {"NOUN", "PROPN", "PRON"}:
        return None
    return SVO(_subtree_span(subj[0]), verb, _subtree_span(obj[0]), passive)


def all_svo_triples(doc: Doc) -> set[tuple[str, str, str]]:
    """Every (subj, verb, obj) lemma triple in the sentence, normalising passives to
    their active roles. Used to check whether a premise already licenses a
    role-reversed hypothesis."""
    out = set()
    for v in doc:
        if v.pos_ not in {"VERB", "AUX"}:
            continue
        subj = [c for c in v.children if c.dep_ == "nsubj"]
        obj = [c for c in v.children if c.dep_ == "dobj"]
        psubj = [c for c in v.children if c.dep_ == "nsubjpass"]
        agent = [g for c in v.children if c.dep_ == "agent" for g in c.children if g.dep_ == "pobj"]
        # relative clauses: "the doctor who saw the lawyer" -> head noun is the subject
        if not subj and v.dep_ == "relcl" and obj:
            subj = [v.head]
        for s in subj:
            s = v.head if s.tag_ in {"WDT", "WP"} else s
            for o in obj:
                o = v.head if o.tag_ in {"WDT", "WP"} else o
                out.add((s.lemma_.lower(), v.lemma_.lower(), o.lemma_.lower()))
        for o in psubj:
            for s in agent:
                out.add((s.lemma_.lower(), v.lemma_.lower(), o.lemma_.lower()))
    return out


def syntactic_displacement(premise: str, hypothesis: str) -> float:
    """Fraction of hypothesis SVO triples whose argument roles are *swapped*
    relative to some premise triple with the same verb. 1.0 = every hypothesis
    relation has reversed roles in the premise (the HANS role-reversal pattern)."""
    hp = all_svo_triples(parse(hypothesis))
    pp = all_svo_triples(parse(premise))
    if not hp:
        return 0.0
    swapped = sum(1 for (s, v, o) in hp if (o, v, s) in pp and (s, v, o) not in pp)
    return swapped / len(hp)


def match_case(new: str, template: str) -> str:
    if template[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def lower_first(text: str) -> str:
    """Lowercase a sentence-initial determiner/common word, keep proper nouns."""
    doc = parse(text)
    if len(doc) and doc[0].pos_ != "PROPN" and doc[0].text != "I":
        return text[:1].lower() + text[1:]
    return text


def normalise_space(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)
