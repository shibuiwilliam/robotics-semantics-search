# Gemini Interactions fixture

`interactions.json` holds sanitized, synthetic Interactions API responses (and SDK errors) for the
hermetic provider tests (`tests/unit/providers/test_gemini_*.py`). It was brought to the shape of
the live API after the paid runs of 2026-12-20/21 (pilot, ER-Sim-Bench base run, judge, audit,
caption and agent pilots; risk R-28).

## What "observed" means here

The live runs did **not** store the raw `Interaction` object. What is on disk (read-only evidence):

* the guard's response cache (`data/.cache/api/*/*.json`): normalised `text`, `usage`
  (`input_tokens`, `output_tokens`, `thought_tokens`), `served_model_version`, and for agent turns
  `calls` (`call_id`, `name`, `arguments`) and `thought_signature`;
* the lake ER records (`data/lake/episodes/*/er/*.json`, `data/lake/agent/*`) and the agent run
  journal: the same values plus per-item `status` (`ok` or `failed` with `error_class`).

So the field names of the raw response (`steps`, `model_output.content[].text`, `usage.total_*`,
`status`, `errors`) come from the `google-genai` 3.6.1 type definitions
(`google.genai._gaos.types.interactions`), which the SDK-surface test validates the fixture against.
The values come from the stored live data.

## Observed live (through the stored normalised records)

* A JSON-schema answer: model text is a JSON string; the response model is
  `gemini-robotics-er-2-preview` (stored as `served_model_version`).
* Usage: `total_input_tokens`, `total_output_tokens` and `total_thought_tokens` are separate and
  thought tokens were non-zero in every sampled call. `total_output_tokens` does NOT include the
  thought tokens (stored calls have output 14 or 15 with thought 147 or 245; an inclusive total
  could not be smaller than its part). The provider books `output + thought` as the output tokens
  (the stored agent journal shows 39 + 42 = 81).
* The `incomplete` end state at the output cap (one stored ER-Sim-Bench item has
  `error_class: incomplete`; its usage was not stored, so the fixture numbers are illustrative).
* A function call: `id` of the form `call_<digits>`, `name`, `arguments` as an object; a
  single call per turn; the turn text is empty; one thought signature per turn (a base64 string of
  272 to 2336 characters; the fixture uses a short synthetic one).
* The agent turns were accepted by the provider, so their `status` was `completed` or
  `requires_action` (the stored records do not say which).

## Unverified (never seen in stored data; fixture entries are SDK-type-derived)

* The raw `status` of a function-calling turn: `requires_action` versus `completed` (the fixture
  has both; the provider accepts both).
* Stateless resend of the history with the thought signature (the stored agent runs worked, but the
  raw request or response of the resend was not kept; only the request body keys are checked
  against the SDK types).
* Thought-token accounting detail: whether the service bills thought tokens at the output price
  (the provider assumes it does; the ledger cost is the provider's estimate, not an invoice).
* A refusal or safety block (`status: failed` with `errors[].code` such as `SAFETY`): no stored
  example; the entries `blocked_billed`, `blocked_unbilled`, `failed_no_reason`, `completed_empty`
  are SDK-type-derived, and so are the `errors` (HTTP error) rows.
* The batch JSONL shape (request lines and result lines): the fixture has none, no live batch ran.
* `usage` of an `incomplete` response and the exact `status` text for other terminal states
  (`cancelled`, `budget_exceeded`, `requires_continuation`).

The `legacy_outputs` section keeps the pre-live spelling (an `outputs` list, a top-level
`block_reason`). The service was never seen returning it; `gemini_robotics.py` still reads it, and
`test_gemini_fixture_shape.py` pins that.
