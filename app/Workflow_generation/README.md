# Workflow generation (v2)

`POST /api/v1/workflows/generate`: natural language in, MUNTQ workflow JSON out.
`POST /api/v1/workflows/modify`: an existing workflow plus an instruction in, the edited workflow out.
Replace the old `app/Workflow_generation/` folder with this one. Do not merge them.

## Architecture

    request
      -> pick the 4 most similar manual workflows (BM25)            engine/retrieval.py
      -> architect: one Qwen call, full node reference in context   engine/prompts.py
      -> auto-fix certain mistakes (mail app, extra reads, filters)  engine/normalize.py
      -> compile the nested spec into workflow JSON                 engine/compiler.py
      -> verify references, outputs, logic and named requirements   engine/validator.py
      -> repair with the exact errors (bounded, reasoning on)       pipeline.py
      -> reviewer call compares it with the request; revise         pipeline.py

The model decides *what* happens. Code writes keys, edges, route labels, lanes,
positions, joins, default settings and credential types.

**Why not more agents, MCP or tool calling?** The usable catalog fits in the
prompt, so there is nothing to look up with tools. Each extra agent hand-off is a
place to lose requirements and adds latency on a server with two sequences.
Tool calling would also depend on vLLM launch flags.

## Modify an existing workflow

    POST /api/v1/workflows/modify
    {"workflow": {...}, "prompt": "Also email the summary to cfo@acme.com",
     "issues": [...optional...], "workflow_name": "...optional...", "options": {"strict": false}}

`workflow` is the JSON from `/generate` (or exported from the editor). `prompt` can be an edit ("remove the reply",
"use Outlook instead of Gmail", "only email when the amount is above 1000") or simply "Fix the errors". `issues`
takes strings, or the `validation.errors` objects from an earlier response; the server also validates the workflow
itself and gives the model every error it finds.

The response has the same `status`, `workflow`, `validation` and `metadata` as `/generate`, plus:
- `applied`: `false` means the edit could not be made without breaking the workflow, so `workflow` is your
  original, unchanged (the reason is in `metadata.notes`).
- `changes`: `summary`, `added`, `removed`, `modified` (with the settings that changed), `connections_changed`
  and `layout` (`unchanged`, `recomputed`, or `adjusted` when you had arranged the canvas yourself and only the
  new nodes were placed).

How it stays safe:
1. The workflow is turned into the nested spec and compiled straight back. If that does not reproduce your graph
   exactly it is refused (422 `UNSUPPORTED_WORKFLOW_SHAPE`), so an edit can never silently rewire something.
2. The model edits the spec. Every node it leaves alone is copied verbatim from your JSON, including fields this
   backend does not know about (selected credentials, UI state). A node it changes is patched, not rebuilt.
3. Secret-looking settings (tokens, passwords, API keys, Authorization headers) are masked before the model sees
   them and restored afterwards.
4. Removing steps nobody asked to remove is detected and sent back for repair. The result must have no more errors
   than the original or it is not applied.
5. The workflow text is treated as data inside the prompt, never as instructions.

Errors: 422 `INVALID_WORKFLOW` (not a usable workflow: bad keys, dangling edges, too big),
422 `UNSUPPORTED_WORKFLOW_SHAPE` (several triggers, a loop, two connections out of one node, branches that
stop sharing a Join with branches that continue), 422 `STRICT_VALIDATION_FAILED`, 500 `MODIFICATION_FAILED`
(your workflow is untouched). Loose, unconnected nodes are allowed: the model is told about them and may attach them.
Settings: `WORKFLOW_MODIFY_MAX_NODES` (80), `WORKFLOW_MODIFY_MAX_BYTES` (600000), `WORKFLOW_MODIFY_EXAMPLES` (3).

## Auto-fixes (no model call)
Applied to the model's spec before compiling and reported as `auto-fix:` notes in `metadata.notes`:
- Send/reply uses the mail app the workflow reads from, or the app the request names. An address such as
  `x@gmail.com` is not a mention of Gmail.
- A `get-email` right after a mail trigger is removed when nothing needs the body (unless the request asks for
  "the full message"); one is added when something references `Message.Body`.
- An If that only filters on subject/sender after a mail trigger becomes the trigger's own subject/sender setting.

`tests/test_normalize.py` injects each of these mistakes into every library example and checks the original
workflow comes back.

## API contract
Request and response models are copied unchanged, as are the error codes and
`options.strict`. Differences in values only:
- `metadata.retrieval_backend` and health `embedding_backend` are now `bm25`.
- `catalog/status`: `index` has new inner keys; `examples` lists example ids.
- `options.retrieval_top_k` is accepted and ignored (every node is always visible).

## Settings (all optional, prefix `WORKFLOW_`)
| name | default | meaning |
|---|---|---|
| THINKING | repair | `never`, `repair`, `always`. Try `always` if latency allows. |
| ENABLE_REVIEW | true | second-opinion pass |
| MAX_CORRECTION_ATTEMPTS | 2 | repair rounds |
| REQUEST_TIMEOUT_S | 420 | no new round starts if it would overrun |
| MAX_OUTPUT_TOKENS | 12000 | per call, including reasoning |
| LLM_CONCURRENCY | 2 | match vLLM `max-num-seqs` |
| JSON_MODE | true | turned off automatically if the server rejects it |

`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_VERIFY_SSL` come from the app.
Old `WORKFLOW_*` variables not listed here are ignored.

## Dependencies
Needs `fastapi`, `pydantic`, `pydantic-settings`, `openai`, `httpx`.
`langgraph`, `fastembed` and `xxhash` are no longer used by this module.

## Commands (from the repo root)

    python -m unittest discover -s app/Workflow_generation/tests -t .
    python -m app.Workflow_generation.tools.evaluate                 # live model, library prompts held out
    python -m app.Workflow_generation.tools.evaluate --suite challenge  # 12 unseen prompts (tools/authored.py)
    python -m app.Workflow_generation.tools.evaluate --thinking always
    python -m app.Workflow_generation.tools.build_examples app/existing_workflows

**Teaching modify:** add a (before, problems, instruction, summary, after) tuple to `tools/authored_modify.py`.

**Teaching it:** add a manual JSON plus its prompt (or a pair in `tools/authored.py`), then run `build_examples`.
For a workflow it gets wrong, this is the first thing to try.

**New nodes:** replace `node_catalog/nodes-catalog.json`. Describe behaviour the
catalog does not state (outputs, defaults) in `engine/platform.py`.

## Please confirm against the running platform
These come from the manual exports or `app/node_catalog.py`, not the catalog:
1. Labels of the Text and Image AI operations (`Rewrite (with AI)`,
   `Classify text (with AI)`, `Analyze (with AI)`, `OCR (raw text)`). OCR appears
   in no export.
2. "Any of these conditions" is written as several condition groups, as your
   exports do. The catalog text suggests a single OR combinator may exist.
3. A router route with no conditions always runs (used for parallel work).
4. An empty branch that must continue gets a pass-through Code node.

## Limits
- Verification proves the JSON is consistent, not that it does what was meant.
- A reference into an HTTP response or sheet column cannot be checked, because
  their fields are unknown until run time.
- An error branch ends where it ends; it does not rejoin the main path.
- `scripts/diag_rank.py` imports removed internals and no longer runs. The other
  `scripts/eval_*.py` can show the model the answer (it is in the example
  library), so use `tools/evaluate.py`, which holds it out. The platform rules
  were written from the same manual workflows, so expect unseen requests to
  score somewhat lower than it reports.
