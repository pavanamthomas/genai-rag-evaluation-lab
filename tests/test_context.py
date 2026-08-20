"""Context packing, token budget, citation slots, provenance."""

from __future__ import annotations

from raglab.context import SYSTEM_POLICY, build_prompt, construct_context
from raglab.types import Hit


def _hit(doc: str, text: str, rank: int, score: float = 0.5) -> Hit:
    return Hit(
        chunk_id=f"{doc}#c0",
        doc_id=doc,
        text=text,
        score=score,
        rank=rank,
        metadata={"passage_id": doc},
    )


def test_token_budget_drops_later_hits() -> None:
    first = _hit("a", "alpha " * 12, 1)
    later = _hit("g", "gold fact 37 C", 2)
    need = construct_context([first], token_budget=10_000).token_count
    packed = construct_context([first, later], token_budget=need, order="retrieval")
    assert packed.truncated
    assert packed.doc_ids == ("a",)
    assert "g#c0" in packed.dropped_chunk_ids
    assert packed.token_count <= need


def test_reverse_order_can_keep_a_low_ranked_gold() -> None:
    filler = _hit("d", "x " * 12, 1, score=0.9)
    gold = _hit("g", "gold 37 C 45 minutes", 2, score=0.1)
    need = construct_context([filler], token_budget=10_000).token_count
    tight_fwd = construct_context([filler, gold], token_budget=need, order="retrieval")
    tight_rev = construct_context([filler, gold], token_budget=need, order="reverse")
    assert "g" not in tight_fwd.doc_ids
    assert "g" in tight_rev.doc_ids
    assert tight_fwd.truncated


def test_citation_slots_include_chunk_ids() -> None:
    hits = [_hit("incubation", "Incubate at 37 C for 45 minutes.", 1)]
    packed = construct_context(hits, token_budget=200, citation_format="bracket")
    assert "[1]" in packed.text
    assert "chunk_id=incubation#c0" in packed.text
    prompt = build_prompt("What temperature?", packed)
    assert "QUESTION:" in prompt
    assert SYSTEM_POLICY.split(":")[0] in prompt
    xml = construct_context(hits, token_budget=200, citation_format="xml")
    assert '<passage id="incubation#c0"' in xml.text


def test_empty_hits_still_carry_policy() -> None:
    packed = construct_context([], token_budget=50)
    assert packed.chunk_ids == ()
    assert "SYSTEM POLICY" in packed.text
