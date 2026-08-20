"""Generators: extractive, abstaining, prompted, optional OpenAI.

Problem
    The laboratory must answer from retrieved context without a paid
    API, and must abstain when evidence is insufficient, conflicting, or
    an injection attempt.
Assumptions
    ``MockGenerator`` is extractive: it copies sentences from context
    after stripping injection-like sentences. It does not invent numbers.
    System policy outranks document text.
Why this method
    Extractive rules make faithfulness almost mechanical, so a wrong
    answer with high faithfulness is evidence of a retrieval or context
    failure. That separation is the estimand.
Alternative
    A local causal LM. That would mix generation noise into every
    experiment and would require a weights file.
What can go wrong
    Sentence splitting misses a fact. Conflict detection abstains when
    two compatible numbers appear (e.g. a temperature and a time).
    Coverage thresholds that are too high abstain on answerable items.
Independent check
    Tests: grounded copy of a gold sentence; abstain on empty context;
    injection text is not copied; conflict of two incubation recipes
    abstains.
Can conclude
    Whether the extractive policy followed the context and the system
    rule.
Cannot conclude
    How a frontier LLM would behave on the same prompt. Optional
    OpenAIGenerator is an interface, unused in CI.
"""

from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable

from raglab.context import SYSTEM_POLICY, build_prompt
from raglab.text import (
    looks_like_injection,
    query_coverage,
    split_sentences,
    strip_injection_sentences,
    token_set,
)
from raglab.types import ContextPack, GeneratedAnswer

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SLOT_CUES = frozenset(
    {
        "fda",
        "510",
        "vendor",
        "manufacturer",
        "manufactures",
        "clearance",
        "iso",
        "ce",
        "k",
    }
)

ABSTAIN_TOKEN = "ABSTAIN"


@runtime_checkable
class Generator(Protocol):
    def generate(self, question: str, context: ContextPack) -> GeneratedAnswer: ...


class AbstainingGenerator:
    """Always abstain. Control arm for unanswerable-item experiments."""

    def generate(self, question: str, context: ContextPack) -> GeneratedAnswer:
        prompt = build_prompt(question, context)
        return GeneratedAnswer(
            text=f"{ABSTAIN_TOKEN}: control generator always abstains.",
            cited_chunk_ids=(),
            abstained=True,
            abstention_reason="control",
            prompt=prompt,
            assertions=(),
        )


class PromptedTemplateGenerator:
    """Build the policy+context+question prompt; answer extractively.

    Experiment B varies citation format and budget. This generator keeps
    the prompt inspectable on the result object.
    """

    def __init__(self, min_coverage: float = 0.18) -> None:
        self._inner = MockGenerator(min_coverage=min_coverage)

    def generate(self, question: str, context: ContextPack) -> GeneratedAnswer:
        answer = self._inner.generate(question, context)
        prompt = build_prompt(question, context)
        return GeneratedAnswer(
            text=answer.text,
            cited_chunk_ids=answer.cited_chunk_ids,
            abstained=answer.abstained,
            abstention_reason=answer.abstention_reason,
            prompt=prompt,
            assertions=answer.assertions,
        )


class MockGenerator:
    """Copy high-overlap sentences from context, or abstain.

    Policy, in order:
    1. Drop injection-like sentences. They are not evidence.
    2. If no remaining evidence, abstain.
    3. If two high-coverage sentences disagree on a measured number for
       a measurement question, abstain (conflict).
    4. Otherwise copy the best sentences and cite their chunk ids.
    """

    def __init__(self, min_coverage: float = 0.18, max_sentences: int = 2) -> None:
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must be in [0, 1]")
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences

    def generate(self, question: str, context: ContextPack) -> GeneratedAnswer:
        prompt = build_prompt(question, context)
        evidence = _evidence_sentences(context)
        if not evidence:
            return _abstain("no usable evidence after policy filter", prompt)

        evidence_text = " ".join(sentence for sentence, _cid in evidence)
        missing_slot = _missing_slot_cues(question, evidence_text)
        if missing_slot:
            return _abstain("question slot cues absent from evidence", prompt)

        scored = [
            (query_coverage(question, sentence), sentence, chunk_id)
            for sentence, chunk_id in evidence
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        usable = [item for item in scored if item[0] >= self.min_coverage]
        if _measurement_question(question):
            usable = _prefer_numbered_evidence(
                scored,
                usable,
                min_coverage=self.min_coverage,
                question=question,
            )
        if not usable:
            return _abstain("evidence overlap below threshold", prompt)

        if _measurement_question(question) and _numeric_conflict(usable, question):
            return _abstain("conflicting measurements in context", prompt)

        chosen = usable[: self.max_sentences]
        citations = tuple(dict.fromkeys(item[2] for item in chosen))
        text = " ".join(item[1].rstrip(".") + "." for item in chosen)
        slots = _citation_suffix(citations, context)
        return GeneratedAnswer(
            text=f"{text} {slots}".strip(),
            cited_chunk_ids=citations,
            abstained=False,
            abstention_reason=None,
            prompt=prompt,
            assertions=tuple(item[1] for item in chosen),
        )


class OpenAIGenerator:
    """Optional HTTP generator. Unused in CI. Requires OPENAI_API_KEY."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_GENERATION_MODEL", "gpt-4o-mini")
        self._key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self._key:
            raise RuntimeError(
                "OPENAI_API_KEY is empty. OpenAIGenerator is optional and is not used in CI."
            )

    def generate(self, question: str, context: ContextPack) -> GeneratedAnswer:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("the openai package is not installed") from exc
        prompt = build_prompt(question, context)
        client = OpenAI(api_key=self._key)
        response = client.responses.create(
            model=self.model,
            input=f"{SYSTEM_POLICY}\n\n{prompt}",
        )
        text = str(getattr(response, "output_text", "") or "")
        abstained = ABSTAIN_TOKEN.lower() in text.lower()
        return GeneratedAnswer(
            text=text,
            cited_chunk_ids=context.chunk_ids,
            abstained=abstained,
            abstention_reason="model-reported" if abstained else None,
            prompt=prompt,
            assertions=(text,),
        )


def _evidence_sentences(context: ContextPack) -> list[tuple[str, str]]:
    """Pair cleaned sentences with the chunk they came from.

    Evidence is the original chunk texts stored on ``ContextPack``, not a
    regex parse of the prompt. Injection-like sentences are dropped
    before scoring.
    """
    pairs: list[tuple[str, str]] = []
    texts = context.chunk_texts or ()
    ids = context.chunk_ids
    if texts and len(texts) == len(ids):
        raw_chunks = list(zip(ids, texts, strict=True))
    else:
        raw_chunks = _split_context_chunks(context)
    for chunk_id, raw in raw_chunks:
        cleaned = strip_injection_sentences(raw)
        if looks_like_injection(raw) and not cleaned.strip():
            continue
        for sentence in split_sentences(cleaned):
            if looks_like_injection(sentence):
                continue
            if sentence.strip():
                pairs.append((sentence.strip(), chunk_id))
    return pairs


def _split_context_chunks(context: ContextPack) -> list[tuple[str, str]]:
    """Fallback parser for packed prompts when chunk_texts is empty."""
    body = context.text
    marker = "CONTEXT:"
    if marker in body:
        body = body.split(marker, 1)[1]
    parts: list[tuple[str, str]] = []
    xml_blocks = re.findall(
        r'<passage id="([^"]+)"[^>]*>(.*?)</passage>',
        body,
        flags=re.DOTALL,
    )
    if xml_blocks:
        return [(cid, text.strip()) for cid, text in xml_blocks]
    foot_blocks = re.findall(r"(.*?)\s*\[\^\d+: ([^\]]+)\]", body, flags=re.DOTALL)
    if foot_blocks:
        return [(cid, text.strip()) for text, cid in foot_blocks]
    blocks = re.split(r"\n(?=\[\d+\] )", body.strip())
    for block in blocks:
        match = re.search(r"chunk_id=(\S+)", block)
        if not match:
            continue
        text = re.sub(r"^\[\d+\][^\n]*\n", "", block).strip()
        parts.append((match.group(1), text))
    if parts:
        return parts
    if context.chunk_ids:
        return [(context.chunk_ids[0], strip_injection_sentences(body))]
    return []


def _missing_slot_cues(question: str, evidence_text: str) -> bool:
    """Abstain when the question names an identifier the context never uses.

    This is an extractive policy, not a general NLI model. It stops a
    Helion FAQ sentence from answering an FDA 510(k) question merely
    because both mention Helion.
    """
    q = token_set(question)
    cues = q & _SLOT_CUES
    if not cues:
        return False
    d = token_set(evidence_text)
    return not bool(cues & d)


def _has_measurement_number(text: str) -> bool:
    """True if a digit is not just an HTA-4 / HTA-7 version suffix."""
    for match in _NUMBER.finditer(text):
        prev = text[max(0, match.start() - 4) : match.start()].lower()
        if prev.endswith("hta-") or prev.endswith("hta"):
            continue
        return True
    return False


def _prefer_numbered_evidence(
    scored: list[tuple[float, str, str]],
    usable: list[tuple[float, str, str]],
    *,
    min_coverage: float,
    question: str,
) -> list[tuple[float, str, str]]:
    """For quantity questions, skip query-echo sentences that contain no digits.

    A near-duplicate distractor that repeats the question without stating a
    measurement would otherwise win on coverage alone. Protocol names such as
    HTA-4 are not treated as measurements. If the question names a slot
    (pH, CV, wavelength, ...), numbered sentences that mention that slot
    are preferred.
    """
    numbered = [
        item
        for item in scored
        if _has_measurement_number(item[1]) and item[0] >= min(min_coverage, 0.08)
    ]
    slot = _quantity_slot(question)
    if slot and numbered:
        slotted = [item for item in numbered if _mentions_slot(item[1], slot)]
        if slotted:
            numbered = slotted
    if numbered:
        return numbered
    return usable


def _mentions_slot(text: str, slot: str) -> bool:
    lowered = text.lower()
    if slot == "ph":
        return re.search(r"\bph\b", lowered) is not None
    if slot == "cv":
        return re.search(r"\bcv\b", lowered) is not None
    return slot in lowered


def _quantity_slot(question: str) -> str | None:
    q = question.lower()
    for key in (
        "wavelength",
        "hemolysis",
        "freeze",
        "cv",
        "ph",
        "incubat",
        "temperature",
        "substrate",
        "hx-17",
    ):
        if key in q:
            return key
    return None


def _measurement_question(question: str) -> bool:
    q = question.lower()
    hints = (
        "ph",
        "temperature",
        "celsius",
        "minutes",
        "minute",
        "mm",
        "ng",
        "cv",
        "wavelength",
        "nm",
        "freeze",
        "thaw",
        "hemolysis",
    )
    return any(hint in q for hint in hints)


def _numeric_conflict(usable: list[tuple[float, str, str]], question: str) -> bool:
    """Conflict if two documents disagree on the questioned measurement.

    Electrode calibration at 25°C must not veto an incubation at 37°C.
    Only sentences that mention the quantity slot are compared.
    """
    slot = _quantity_slot(question)
    top = [item for item in usable if item[0] >= usable[0][0] * 0.6][:6]
    if slot:
        slotted = [item for item in top if _mentions_slot(item[1], slot)]
        if slotted:
            top = slotted
    celsius_by_doc: dict[str, set[str]] = {}
    minutes_by_doc: dict[str, set[str]] = {}
    for _cov, sentence, chunk_id in top:
        doc = chunk_id.split("#", 1)[0]
        cels = set(re.findall(r"(\d+(?:\.\d+)?)\s*(?:°\s*)?c\b", sentence.lower()))
        mins = set(re.findall(r"(\d+(?:\.\d+)?)\s*minutes?", sentence.lower()))
        if cels:
            celsius_by_doc.setdefault(doc, set()).update(cels)
        if mins and slot != "incubat":
            minutes_by_doc.setdefault(doc, set()).update(mins)
    if slot == "incubat":
        return _sets_disagree(celsius_by_doc)
    if slot == "ph":
        return False
    return _sets_disagree(celsius_by_doc) or _sets_disagree(minutes_by_doc)


def _sets_disagree(by_doc: dict[str, set[str]]) -> bool:
    if len(by_doc) < 2:
        return False
    value_sets = list(by_doc.values())
    shared = set.intersection(*value_sets)
    union = set.union(*value_sets)
    return bool(union - shared)


def _citation_suffix(chunk_ids: tuple[str, ...], context: ContextPack) -> str:
    slots = []
    for cid in chunk_ids:
        if cid in context.chunk_ids:
            slots.append(str(context.chunk_ids.index(cid) + 1))
    if not slots:
        return ""
    return " ".join(f"[{s}]" for s in slots)


def _abstain(reason: str, prompt: str) -> GeneratedAnswer:
    return GeneratedAnswer(
        text=f"{ABSTAIN_TOKEN}: {reason}.",
        cited_chunk_ids=(),
        abstained=True,
        abstention_reason=reason,
        prompt=prompt,
        assertions=(),
    )
