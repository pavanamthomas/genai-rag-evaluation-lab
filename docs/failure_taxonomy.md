# Failure taxonomy

Stages are ordered. **Earliest failure** is the first stage whose output
already made a correct, policy-respecting answer impossible without
hallucination.

## Retrieval failure

The question is answerable. At least one gold document id exists. None
of those ids appear in the retrieved set of size \(k\).

A generator that then copies a distractor can be **faithful** and
**incorrect**. That is still a retrieval failure. Blaming the generator
would hide the ranking error.

## Context failure

Gold was retrieved, but packing dropped every gold chunk (token budget
or order). The generator never saw the evidence.

## Generation failure

Gold reached the packed context, and the generator still abstained,
emitted an unsupported assertion, or missed the gold answer. For
unanswerable items, a non-abstention is a generation failure
(hallucination). Copying injection text that the policy forbids is a
generation failure even if that chunk was retrieved.

## Non-failure

Unanswerable question + abstention. Answerable question + gold in
context + grounded correct answer.

## Flags that must not be collapsed

`retrieval_failure` and `generation_failure` are separate booleans.
They can both be true (nothing useful retrieved **and** an unfaithful
extra claim). They are never OR-ed into a single “RAG quality” score in
this package.

See `FLAGSHIP_RAG_FAILURE_ANALYSIS.md` for one walked example.
