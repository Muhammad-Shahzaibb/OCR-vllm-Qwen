"""Capability registry — canonical operations, provider policy and typed I/O.

Every semantic failure this refactor targets comes back to one missing piece of
shared vocabulary: the planner, the resolver, the data-flow mapper and the
configurator each guessed what a step *does*.  This module is that vocabulary,
derived from the catalog only (no catalog edits, no scenario special cases):

* **Operations** — a small canonical taxonomy (``email.send`` vs
  ``email.reply``, ``sheet.read`` vs ``sheet.write``, ``ai.extract`` vs
  ``ai.classify`` …).  A step and a node are compatible only when their
  operation sets intersect, so a "reply" requirement can never be satisfied by
  a "send" node and a read requirement can never be satisfied by a write node.
* **Provider policy** — ``muntq.ai-operation`` is the default node for *every*
  AI requirement; a third-party model node is chosen only when the request
  explicitly names that provider *and* the node supports the operation.
  Otherwise the step stays unresolved — never silently substituted.
* **Typed I/O** — output value types inferred from ``sampleOutput`` plus
  path/description heuristics, the input class each catalog key expects, and
  the condition-operand rules that keep a numeric test off a boolean output.

Everything here is pure and deterministic; it is the layer the resolver,
data-flow, configurator and validator all read from.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------- #
# 1. value types
# --------------------------------------------------------------------------- #

TEXT = "TEXT"
NUMBER = "NUMBER"
BOOLEAN = "BOOLEAN"
ID = "ID"
TIMESTAMP = "TIMESTAMP"
FILE = "FILE"
ROWS = "ROWS"
OBJECT = "OBJECT"
UNKNOWN = "UNKNOWN"

#: What a scalar field can hold (addresses, ids, subjects, numbers …).
SCALAR_TYPES = frozenset({TEXT, ID, TIMESTAMP, NUMBER, BOOLEAN, FILE})
#: What a collection field can hold (rows of a sheet, an object payload …).
STRUCTURED_TYPES = frozenset({ROWS, OBJECT})
ALL_TYPES = SCALAR_TYPES | STRUCTURED_TYPES | {UNKNOWN}

#: Input classes a catalog key belongs to (see :func:`input_type_class`).
CLASS_FREE = "free"       # authored text: anything may be mapped into it
CLASS_SCALAR = "scalar"   # one value: an address, an id, a name, a number
CLASS_ROWS = "rows"       # a location holding rows/an object, never a scalar

_ISO_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
)

# --------------------------------------------------------------------------- #
# 2. the operation taxonomy
# --------------------------------------------------------------------------- #

OPERATIONS: dict[str, str] = {
    "trigger.receive_email": "receive an email/message",
    "trigger.schedule": "start on a schedule",
    "trigger.form_submit": "start on a form submission",
    "trigger.webhook": "start on a webhook call",
    "email.send": "send an email",
    "email.reply": "reply to an email",
    "email.read": "read/fetch an email",
    "sheet.read": "read a spreadsheet",
    "sheet.write": "add/update a spreadsheet row",
    "sheet.create": "create a spreadsheet",
    "sheet.delete": "delete a spreadsheet/sheet",
    "ai.extract": "extract structured data with AI",
    "ai.classify": "classify with AI",
    "ai.summarize": "summarize with AI",
    "ai.generate": "generate text with AI",
    "data.aggregate": "aggregate items",
    "data.transform": "transform/reshape fields",
    "data.split": "split items",
    "data.filter": "filter items",
    "data.convert_file": "convert to a file",
    "data.read_file": "read rows from a file",
    "record.get": "read a record",
    "record.create": "create a record",
    "record.update": "update a record",
    "code.run": "run custom code",
    "http.request": "call an API",
    "condition.branch": "branch on a condition",
    "join.merge": "join branches",
    "wait.pause": "wait/pause",
    "text.parse": "parse text",
    "document.ocr": "OCR a document",
}

#: AI operations — these alone are subject to the provider policy.
AI_OPS = frozenset(
    {"ai.extract", "ai.classify", "ai.summarize", "ai.generate", "ai.analyze"}
)

#: Applications that provide an AI operation node.
AI_PROVIDER_APPS = frozenset({"muntq", "openai", "anthropic", "gemini"})
#: The deployment default: every AI requirement lands here unless asked otherwise.
DEFAULT_AI_APP = "muntq"

#: Operation sets that describe *the same axis* at different specificity.  When a
#: requirement mentions both members the more specific one wins, so "read the
#: sheet and add a row" is covered by a writer, never by a reader alone.
_CONFLICT_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"email.send", "email.reply"}), "email.reply"),
    (frozenset({"sheet.read", "sheet.write"}), "sheet.write"),
    (frozenset({"data.aggregate", "data.retrieve"}), "data.aggregate"),
    (frozenset({"ai.extract", "ai.classify"}), "ai.extract"),
    # A scheduled entry point that then reads messages ("Every morning, search
    # Gmail for unread emails …") describes ONE trigger: the schedule fires,
    # the reading happens in the follow-up steps.  Requiring both would block
    # the schedule node (no inbox) *and* the inbox node (no schedule).
    (frozenset({"trigger.schedule", "trigger.receive_email"}), "trigger.schedule"),
)

#: Specific operations that *also* satisfy a more general requirement.  A
#: spreadsheet read **is** a data retrieval, an API call often is too — the
#: taxonomy's ``data.retrieve`` sits above them.  Only the generalisation is
#: stored: a generic node never becomes able to do a specific operation.
_OP_GENERAL: dict[str, frozenset[str]] = {
    "sheet.read": frozenset({"data.retrieve"}),
    "email.read": frozenset({"data.retrieve"}),
    "record.get": frozenset({"data.retrieve"}),
    "data.read_file": frozenset({"data.retrieve"}),
    "http.request": frozenset({"data.retrieve"}),
    # A pass-through filter evaluates a condition over items — it IS the
    # branching test for "let only the complaints through" (X25/M11).
    "data.filter": frozenset({"condition.branch"}),
}


def implied_operations(ops: Iterable[str]) -> frozenset[str]:
    """``ops`` closed under the generalisation table (see ``_OP_GENERAL``)."""
    out = set(ops)
    for op in tuple(out):
        out |= _OP_GENERAL.get(op, frozenset())
    return frozenset(out)

#: Phrase → operations.  Matched against *stemmed* words on both sides, so
#: "sends"/"sending" match "send".  Order only matters for readability; the
#: intersection test does the real work.
_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # --- triggers ------------------------------------------------------- #
    ("trigger.schedule", (
        "schedule", "scheduled", "every day", "every hour", "every minute",
        "every week", "every month", "daily", "weekly", "monthly", "cron",
        "interval", "at 9am", "each day", "each hour",
        # periodicity language the analyzer passes through verbatim: an
        # action node can never satisfy it, so deriving it keeps e.g. an
        # email trigger from out-ranking the schedule trigger.
        "each month", "end of month", "end of each month", "end of the month",
        "month end", "every morning", "each morning", "every evening",
        "every night", "every year", "each year", "annually", "quarterly",
    )),
    ("trigger.form_submit", (
        "form", "forms", "survey", "submission", "submitted", "submit the form",
    )),
    ("trigger.webhook", ("webhook", "http call", "api call", "http request arrives")),
    ("trigger.receive_email", (
        "email arrives", "message arrives", "mail arrives", "new email",
        "new message", "new mail", "inbox", "receives an email",
        "receive an email", "email is received", "message is received",
        "email arrives", "arrives in outlook", "arrives in gmail",
    )),
    # --- messaging ------------------------------------------------------ #
    ("email.reply", (
        "reply to", "replying to", "send a reply", "respond to",
        "answer the email", "answer this email", "answer the message",
        "reply back", "send an acknowledgement",
    )),
    ("email.send", (
        "send an email", "send email", "send a message", "send messages",
        "send mail", "email the", "email a", "email this", "email these",
        "email them", "email finance", "email the team", "mail the",
        "forward the", "forward this", "notify by email", "send a notification",
        "send notifications", "notify the", "share the file by email",
        "send a copy", "email notification", "notify the user",
        # "Send the complaint message to the Outlook support inbox" — the app
        # name between "send an" and "email" breaks the contiguous phrase, so
        # the inbox itself carries the capability.
        "support inbox", "to the inbox", "into the inbox",
        # "Alert maintenance with a new Outlook email" (P29) — "alert" never
        # co-occurs with a node description, so it is a pure send head.
        "alert",
    )),
    ("email.read", (
        "get an email", "fetch the email", "fetch emails", "read the email",
        "read the message", "list emails", "read emails", "open the message",
        # N31/M15: "use the Gmail node to search for the latest unread email".
        # The single word also matches the node's own description ("Searches
        # Gmail or retrieves a specific message"), so the capability axis
        # selects the search node instead of a send node.
        "search", "search for", "search emails", "search for the latest",
        "latest unread", "unread email", "unread message", "find the email",
        "find an email", "look up the email",
        # X24: "Take the body of the email" — the bare word "body" is unsafe
        # (the *send* nodes' descriptions map recipient/subject/body), the
        # full phrase can only describe reading the message.
        "body of the email", "body of this email", "body of the message",
        "email body", "message body", "take the body", "read the body",
    )),
    # --- sheets --------------------------------------------------------- #
    ("sheet.write", (
        "add a row", "add the row", "add rows", "append a row", "append rows",
        "write a row", "write to the sheet", "write to the spreadsheet",
        "update a row", "update the row", "update the sheet",
        "update the spreadsheet", "record the claim", "record the sale",
        # "log the run summary" is NOT a sheet write when the request hands
        # it to a Code node — a bare "log" implied sheet.write and hard-
        # filtered the Code node out of its own step (M18).
        "save it to a spreadsheet", "save to a spreadsheet",
        "add to a spreadsheet", "add to the spreadsheet",
        "insert a row", "write the status back",
        "to a spreadsheet", "to the spreadsheet", "into a spreadsheet",
        "to a sheet", "to the sheet",
        # "save the extracted information as a new row in Google Sheets" — the
        # action is the row write; "as a new row" is specific enough never to
        # describe a read.
        "as a new row", "new row in",
        # "Record that the customer was checked" / "record the approval" — the
        # record IS the row.
        "record the", "record that", "records the",
        # M15/X28: "Save each classification as a row …" word the step around
        # the row, not around "add" — and no node description says "as a row".
        "as a row", "one row per", "into a row", "save as a row",
    )),
    ("sheet.read", (
        # NOTE: the bare word "read" deliberately does NOT appear here — that
        # single token is what made "…or read text with MUNTQ AI" claim the
        # sheet-reading capability.
        "read the sheet", "read the spreadsheet",
        "read spreadsheet rows", "read rows", "get data from",
        "fetch rows", "load the sheet", "read the csv", "read sales data",
        "read the data from the sheet", "reads spreadsheet rows",
    )),
    ("sheet.create", (
        "create a spreadsheet", "create the spreadsheet", "new spreadsheet",
        "create a sheet", "make a spreadsheet",
    )),
    ("sheet.delete", (
        "delete the spreadsheet", "delete the sheet", "delete a sheet",
        "delete a spreadsheet", "remove the spreadsheet",
    )),
    # --- AI ------------------------------------------------------------- #
    ("ai.extract", (
        "extract", "extracting", "parse", "parsing", "pull the data",
        "read the text", "recognize text", "recognise text", "ocr",
        "turn the pdf into", "read the pdf",
    )),
    ("ai.classify", (
        "classify", "classifying", "classification", "categorize",
        "categorise", "categorize", "decide which", "label the",
        "determine the type", "route the document",
        # M08/X25/X28/M18 word the same AI operation as tagging, labelling or
        # scoring ("tag each comment", "label it as a complaint", "score the
        # lead").  No node description contains these words, so they can only
        # add the capability to steps that say it — never re-rank a node.
        "tag", "label", "labelling", "score the", "scoring",
    )),
    ("ai.summarize", (
        # no bare "summary": "save the summary to a spreadsheet" is a sheet
        # write, not an AI operation.
        "summarize", "summarise", "condense", "tldr",
        "summarize the", "brief overview", "summarize the feedback",
    )),
    ("ai.generate", (
        "generate text", "write an answer", "ask the model", "prompt the model",
        "rewrite",
        # M13/X29: "draft a suggested response", "describe what the image
        # shows" — generation wording the manual JSONs answer with the AI node
        # ("describe"/"draft" appear in no node description, verified).
        "describe", "draft a", "draft an", "draft the", "to draft",
        "write a short",
    )),
    # --- data ----------------------------------------------------------- #
    ("data.aggregate", (
        "aggregate", "aggregate the", "combine the rows", "combine the items",
        "collect the", "roll up", "total the", "sum the", "count the rows",
        "one item with all",
    )),
    ("data.retrieve", (
        "retrieve", "look up", "fetch the records", "query the records",
    )),
    ("data.transform", (
        "transform", "reshape", "rename the fields", "trim the fields",
        "map the fields", "edit the fields", "set the fields",
    )),
    ("data.split", ("split out", "split the", "one item per", "explode")),
    ("data.filter", (
        "filter the", "only the rows", "keep only", "remove rows",
        # "Let only the complaints through … and drop the rest" / "filter to
        # keep only products whose price is below …" — the request words the
        # step as filtering; without these the step fell to the if-node.
        "let only", "drop the rest", "filter to",
    )),
    ("data.convert_file", (
        "convert", "convert to file", "convert to csv", "convert to excel",
        "convert to xlsx", "convert to json", "convert it to excel",
        "convert the file", "save it as excel", "write to csv",
        "into an excel file", "into a csv file", "base64 to file",
    )),
    ("data.read_file", (
        "read the csv file", "read the excel file", "read rows from the file",
        "read the attachment rows",
    )),
    # --- records / integrations ----------------------------------------- #
    ("record.create", (
        "create a record", "create the record", "create records",
        "create an order", "create a lead", "post a new record",
        "posts a record", "insert a record", "create the customer",
        "new record",
    )),
    ("record.get", (
        "get a record", "get the record", "fetch the record",
        "read the record", "read records", "read a record",
        "list records", "lists records", "gets a record",
    )),
    ("record.update", (
        "update a record", "update the record", "update records",
        "change the record", "change records", "write records",
        "updates records",
    )),
    ("code.run", (
        "run a script", "run code", "run a function", "custom script",
        "javascript", "python script", "with code",
        # "Use a Code node to calculate …" / "finish with a Code node that
        # logs the run summary" — the tool name IS the capability; without
        # it these steps fell through to an aggregate/filter node.
        "code node", "use a code", "using a code", "with a code",
        # The arithmetic itself: "compute the SLA countdown" when the planner
        # drops the tool name.  Neither word occurs in any node description,
        # so the capability can only come from the step's own statement.
        "compute", "calculate",
    )),
    ("http.request", (
        "call the api", "api request", "http request", "make a request",
        "call the endpoint", "rest api", "webhook call to",
        "external api", "api endpoint",
    )),
    ("text.parse", ("parse the text", "parse text", "parse the payload")),
    ("document.ocr", ("ocr", "scanned document", "scan the document")),
    # --- control flow --------------------------------------------------- #
    ("condition.branch", (
        "if the", "whether the", "test whether", "check whether",
        "based on whether", "condition", "branch when", "if this",
    )),
    ("join.merge", ("merge the branches", "join the branches", "combine both branches")),
    ("wait.pause", (
        "wait", "wait for", "wait until", "pause for", "delay the",
        "wait a while", "wait for approval", "wait for someone",
        # "Pause the workflow execution for 2 days" — the head verb itself is
        # the capability (the approval node shares it, the ranker then tilts to
        # the time-based node when the request states a duration).
        "pause", "pauses", "pausing", "delay", "delays", "hold the run",
        # The platform's Approval node *is* a pause until a human decides
        # ("Pauses a run until a person approves or rejects it"), and the
        # taxonomy already maps "wait for approval" to this operation — these
        # phrases extend the same vocabulary to "send … for approval".
        "for approval", "submit for approval", "send for approval",
        "approval feature", "approves or rejects", "pauses a run",
        "approve or reject",
    )),
)

#: Operation → the catalog's own ``operation`` option value, where the node
#: declares that axis (muntq / LLM nodes: Extract (with AI) · Classify file
#: (with AI) · Summarize (with AI) · Document Q&A).
_OP_OPTION: dict[str, str] = {
    "ai.extract": "Extract (with AI)",
    "ai.classify": "Classify file (with AI)",
    "ai.summarize": "Summarize (with AI)",
}
_OPTION_OP: dict[str, str] = {
    "extract": "ai.extract",
    "classify": "ai.classify",
    "summarize": "ai.summarize",
}

#: Deterministic preference when a step implies several catalog operations.
_OP_ORDER: tuple[str, ...] = ("ai.extract", "ai.classify", "ai.summarize")


def operation_option_for(ops: Iterable[str], options: Sequence[str]) -> str | None:
    """The ``operation`` option these step operations imply, when unambiguous.

    Only the AI axis (Extract · Classify · Summarize) is derived this way —
    format choices like "Convert to Excel" carry user intent the catalog cannot
    infer, so they are never guessed.
    """
    wanted = set(ops)
    for op in _OP_ORDER:
        if op in wanted:
            option = _OP_OPTION.get(op)
            if option and option in options:
                return option
    return None

#: Trigger operation by the node's application.
_TRIGGER_APP: dict[str, str] = {
    "schedule": "trigger.schedule",
    "form": "trigger.form_submit",
    "webhook": "trigger.webhook",
    "gmail": "trigger.receive_email",
    "outlook": "trigger.receive_email",
}

#: Every trigger operation (stripped from non-trigger nodes).
_TRIGGER_OPS = frozenset(
    {"trigger.schedule", "trigger.form_submit", "trigger.webhook", "trigger.receive_email"}
)

# --------------------------------------------------------------------------- #
# 3. provider policy
# --------------------------------------------------------------------------- #

_PROVIDER_ALIASES: tuple[tuple[str, str], ...] = (
    ("muntq ai", "muntq"),
    ("muntq.ai", "muntq"),
    ("muntq", "muntq"),
    ("open ai", "openai"),
    ("openai", "openai"),
    ("chatgpt", "openai"),
    ("gpt-4", "openai"),
    ("gpt", "openai"),
    ("anthropic", "anthropic"),
    ("claude", "anthropic"),
    ("gemini", "gemini"),
    ("google ai", "gemini"),
    ("google gemini", "gemini"),
)


# --------------------------------------------------------------------------- #
# 4. text helpers
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalise(text: Any) -> str:
    """Lowercase, punctuation-free, whitespace-collapsed text."""
    return " ".join(_TOKEN_RE.findall(str(text or "").lower()))


def _stem_word(word: str) -> str:
    """One cheap, *symmetric* inflection stripper.

    Both sides of every comparison run through this function, so a lossy rule
    is harmless as long as it is applied consistently ("arrives", "arriving"
    and the phrase "arrives" all collapse to the same token).
    """
    current = word
    for _ in range(3):
        if len(current) <= 3:
            break
        if current.endswith("ies") and len(current) > 4:
            current = current[:-3] + "y"
            continue
        stripped = False
        for suffix in ("ing", "ed", "es", "s"):
            if not current.endswith(suffix):
                continue
            if suffix == "s" and current.endswith(("ss", "us", "is")):
                continue
            if len(current) - len(suffix) < 3:
                continue
            current = current[: -len(suffix)]
            stripped = True
            break
        if stripped:
            continue
        if current.endswith("e") and len(current) > 4:
            current = current[:-1]
            continue
        break
    return current


def stemmed_words(text: Any) -> set[str]:
    """Stemmed tokens — the unit operation phrases are matched on."""
    return {_stem_word(w) for w in _TOKEN_RE.findall(str(text or "").lower())}


#: Words after which an ``-ed`` token is a *modifier of data* rather than the
#: step's own verb: "…calculate the total from **the retrieved** records".
_MODIFIER_PRECEDERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    "some", "any", "each", "every", "another", "such",
    "from", "with", "into", "of", "in", "on", "via", "using",
    "per", "after", "without",
})


def _adjectival(surface: list[str], index: int) -> bool:
    """Is the ``-ed`` token at ``index`` a data modifier, not the verb?

    "Use a Code node to calculate the total **from the retrieved** records"
    describes *which* records — it does not demand that this step retrieve
    anything.  Treating the bare phrase "retrieve" as a required capability
    hard-filtered the Code node out of its own step.
    """
    token = surface[index]
    if len(token) <= 4 or not token.endswith("ed"):
        return False
    return index > 0 and surface[index - 1] in _MODIFIER_PRECEDERS


#: Determiners after which "new" is an *anaphoric* reference, not a creation
#: demand: "add the metrics **to the new spreadsheet**" points at the file the
#: previous step created — it does not ask this step to create anything.
#: "a/an new X" ("create **a new** spreadsheet") keeps its creation meaning.
_ANAPHORIC_DETERMINERS = frozenset({
    "the", "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their", "same", "above",
})


def _anaphoric_new(surface: list[str] | None, index: int) -> bool:
    """Is the token at ``index`` the "new" of ``<determiner> new <noun>``?"""
    if surface is None or index <= 0 or surface[index] != "new":
        return False
    return surface[index - 1] in _ANAPHORIC_DETERMINERS


def _phrase_in(
    phrase: str, tokens: list[str], surface: list[str] | None = None
) -> bool:
    """Does ``phrase`` occur in the stemmed token stream?

    Single words match anywhere; multi-word phrases must appear *in order*,
    which is what keeps "Send dynamic replies" from matching "send an email".
    When the unstemmed ``surface`` words are given, an ``-ed`` word used as a
    data modifier ("the retrieved records") does not count as a match — and
    neither does "the new spreadsheet", which names an object that already
    exists from the reader's point of view instead of demanding a creation.
    """
    wanted = [_stem_word(w) for w in _TOKEN_RE.findall(phrase.lower())]
    if not wanted:
        return False
    if len(wanted) == 1:
        return any(
            token == wanted[0]
            and not (surface is not None and _adjectival(surface, i))
            and not (surface is not None and _anaphoric_new(surface, i))
            for i, token in enumerate(tokens)
        )
    span = len(wanted)
    return any(
        tokens[i : i + span] == wanted
        and not (surface is not None and _adjectival(surface, i))
        and not (surface is not None and _anaphoric_new(surface, i))
        for i in range(len(tokens) - span + 1)
    )


def operations_for_text(*texts: Any) -> set[str]:
    """Operations implied by free text (step intent, node name/description)."""
    tokens: list[str] = []
    surface: list[str] = []
    for text in texts:
        if not text:
            continue
        words = _TOKEN_RE.findall(str(text).lower())
        tokens.extend(_stem_word(w) for w in words)
        surface.extend(words)
    if not tokens:
        return set()
    out: set[str] = set()
    for op, phrases in _PHRASES:
        if any(_phrase_in(p, tokens, surface) for p in phrases):
            out.add(op)
    return out


def narrow_operations(ops: Iterable[str]) -> set[str]:
    """Apply the conflict-group precedence (reply over send, write over read …).

    Only when a group is genuinely *ambiguous* — two members present at once —
    does the more specific one win; a step that only says "send" keeps
    ``email.send``.
    """
    out = set(ops)
    for group, preferred in _CONFLICT_GROUPS:
        present = out & group
        if len(present) > 1:
            out -= present - {preferred}
    return out


# --------------------------------------------------------------------------- #
# 5. node capabilities
# --------------------------------------------------------------------------- #


def operation_options(entry: dict[str, Any]) -> list[str]:
    """The declared values of a node's ``operation`` input, if it has one."""
    for spec in entry.get("inputs") or []:
        if isinstance(spec, dict) and spec.get("key") == "operation":
            raw = spec.get("options")
            if isinstance(raw, list):
                return [str(v) for v in raw]
            if isinstance(raw, str) and raw.strip():
                return [p.strip() for p in raw.split("·") if p.strip()]
    return []


def node_provider(entry: dict[str, Any]) -> str | None:
    """The AI provider behind this node (``None`` for non-AI nodes)."""
    app = str(entry.get("appId") or "").strip().lower()
    return app if app in AI_PROVIDER_APPS else None


def node_operations(entry: dict[str, Any]) -> frozenset[str]:
    """Every operation this catalog node can perform."""
    text = " ".join(
        str(entry.get(k) or "") for k in ("name", "description", "summary")
    )
    ops = operations_for_text(text)

    for option in operation_options(entry):
        mapped = _OPTION_OP.get(option.strip().lower())
        if mapped:
            ops.add(mapped)
        ops |= operations_for_text(option)

    if entry.get("isTrigger"):
        app = str(entry.get("appId") or "").strip().lower()
        if app in _TRIGGER_APP:
            ops.add(_TRIGGER_APP[app])
    else:
        # trigger wording in an action's description ("… starts the scenario")
        # describes what happens *upstream*, not what this node does.
        ops -= set(_TRIGGER_OPS)

    if entry.get("branching"):
        ops.add("condition.branch")
    if entry.get("joins"):
        ops.add("join.merge")
    # An SAP node reads *and* writes records ("Lists or writes records …"); the
    # app id is the catalog's own statement of that capability.
    if str(entry.get("appId") or "").strip().lower() == "sap":
        ops |= {"record.get", "record.create", "record.update"}
    # The manual JSONs never use Gmail's dedicated reply node — a Gmail reply
    # is exported as gmail.send-message (it carries Message.ThreadId, so the
    # thread context is there); only the single Outlook export keeps
    # outlook.reply-email.  Granting the send node the reply capability keeps
    # a reply step eligible for both, so ranking (and the send-for-reply swap
    # in the resolver) can choose the JSON's idiom instead of a hard filter
    # forcing the reply node.
    if str(entry.get("nodeTypeId") or "") == "gmail.send-message":
        ops.add("email.reply")

    return frozenset(ops)


_NODE_OPS_CACHE: dict[str, frozenset[str]] = {}


def cached_node_operations(entry: dict[str, Any]) -> frozenset[str]:
    """Memoised :func:`node_operations` (the catalog is static per process)."""
    type_id = str(entry.get("nodeTypeId") or "")
    if not type_id:
        return node_operations(entry)
    hit = _NODE_OPS_CACHE.get(type_id)
    if hit is None:
        hit = node_operations(entry)
        _NODE_OPS_CACHE[type_id] = hit
    return hit


def clear_operation_cache() -> None:
    _NODE_OPS_CACHE.clear()


# --------------------------------------------------------------------------- #
# 6. step / requirement capabilities
# --------------------------------------------------------------------------- #


def trigger_operations(*texts: Any) -> set[str]:
    """The trigger operation implied by a trigger step / requirement."""
    vocab: set[str] = set()
    for text in texts:
        vocab |= stemmed_words(text)
    out: set[str] = set()
    if vocab & {"schedule", "daily", "weekly", "monthly", "cron", "hour", "minute", "day"}:
        out.add("trigger.schedule")
    if vocab & {"form", "survey", "submission", "submit"}:
        out.add("trigger.form_submit")
    if vocab & {"webhook"}:
        out.add("trigger.webhook")
    if vocab & {"email", "message", "mail", "inbox", "outlook", "gmail"}:
        out.add("trigger.receive_email")
    return out


def requirement_operations(req: Any) -> set[str]:
    """Operations an analyzed requirement demands (kind hint + description)."""
    kind = str(getattr(req, "kind", "") or "").strip().lower()
    hint = {
        "send": {"email.send"},
        "reply": {"email.reply"},
        "extract": {"ai.extract"},
        "transform": {"data.transform"},
        "wait": {"wait.pause"},
    }.get(kind, set())
    ops = operations_for_text(
        getattr(req, "description", "") or "",
        getattr(req, "target_app", "") or "",
        getattr(req, "source_app", "") or "",
    )
    ops |= hint
    return narrow_operations(ops)


#: Non-action words an action step may open with ("Use MUNTQ to …", "Then
#: save …") — the head verb is the first word past these.
_HEAD_SKIP = frozenset({
    "the", "a", "an", "and", "but", "or", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "into", "then", "that", "this", "it", "its", "is",
    "are", "be", "as", "use", "using", "please", "also", "have", "has", "let",
    "need", "want", "should", "must", "new", "only", "when", "whenever", "if",
    "once", "again", "each", "every", "any", "all",
})

#: Heads that file/store rows into a spreadsheet even when the request never
#: says "add"/"write" ("File receipts into the expense sheet", X28; "log it in
#: the issues sheet", X29).  Gated on the head *and* a sheet object so
#: "convert the file into a spreadsheet" keeps ``data.convert_file`` alone.
_SHEET_WRITE_HEADS = frozenset({"file", "store", "save", "log", "note"})
_SHEET_OBJECT_RE = re.compile(
    r"\b(sheet|sheets|spreadsheet|rows?|tab|workbook|worksheet)\b"
)

#: Terminal operation families and the head verbs that choose between them.
#: A statement spanning two families ("summarize the comments and email the
#: results") is one step whose head verb names the node that must host it;
#: the remaining family's work belongs to a follow-up step.
_TERMINAL_FAMILIES: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"ai.extract", "ai.classify", "ai.summarize", "ai.generate", "ai.analyze"}),
        frozenset({
            "classify", "categorize", "categorise", "summarize", "summarise",
            "extract", "parse", "translate", "generate", "describe", "draft",
            "tag", "label", "recognize", "recognise", "ask", "prompt",
            "rewrite", "determine", "decide", "score", "condense",
        }),
    ),
    (
        frozenset({"email.send", "email.reply"}),
        frozenset({
            "send", "email", "mail", "forward", "reply", "respond", "answer",
            "notify", "share", "alert",
        }),
    ),
    (
        frozenset({"sheet.write"}),
        frozenset({
            "file", "store", "save", "log", "record", "note", "add",
            "append", "insert", "update",
        }),
    ),
)

#: What a condition step may require: its test only.  Action wording in a
#: condition statement describes what happens *on* a branch, downstream.
_BRANCH_OPS = frozenset({"condition.branch", "data.filter"})


def _first_content_word(text: Any) -> str:
    for word in _TOKEN_RE.findall(str(text or "").lower()):
        if len(word) >= 3 and word not in _HEAD_SKIP:
            return word
    return ""


def _narrow_terminal_by_head(intent: Any, ops: set[str]) -> set[str]:
    """Keep only the terminal family the step's head verb names (A3)."""
    present = [fam for fam, _heads in _TERMINAL_FAMILIES if ops & fam]
    if len(present) < 2:
        return ops
    head = _first_content_word(intent)
    for fam, heads in _TERMINAL_FAMILIES:
        if head in heads and ops & fam:
            return ops - set().union(
                *(other for other, _h in _TERMINAL_FAMILIES if other is not fam)
            )
    return ops


def step_operations(step: Any, analysis: Any = None) -> frozenset[str]:
    """Operations an abstract step demands, narrowed by conflict precedence.

    The step's own statement (intent + condition) is the primary evidence.
    ``requires``/``produces`` name *data* ("the extracted leave request
    details", "the incoming webhook payload") — deriving operations from them
    demanded ``ai.extract`` from an approval step and ``trigger.webhook`` from
    a code step.  The operation axis and the requirement descriptions are only
    consulted when the primary statement implies nothing on its own.
    """
    kind = str(getattr(step, "kind", "action") or "action")
    primary: list[Any] = [getattr(step, "intent", "") or ""]

    condition = getattr(step, "condition", None)
    if condition is not None:
        primary.append(getattr(condition, "description", "") or "")

    if kind == "trigger":
        primary.append(getattr(step, "app", "") or "")
        trigger = getattr(analysis, "trigger", None) if analysis is not None else None
        if trigger is not None:
            primary += [
                getattr(trigger, "event", "") or "",
                getattr(trigger, "source_app", "") or "",
                getattr(trigger, "schedule", "") or "",
            ]

    ops = operations_for_text(*primary)

    if kind == "trigger":
        ops |= trigger_operations(*primary)
    elif kind == "condition":
        ops.add("condition.branch")
    elif kind == "join":
        ops.add("join.merge")

    # An action can never be served by a trigger node (hard filter), and
    # ``node_operations`` strips trigger wording from every non-trigger
    # node — so a ``trigger.*`` requirement derived from an action's text
    # makes the step unresolvable *by construction*.  The wording is
    # incidental: "a new tab called Weekly Metrics" names an object, not
    # a schedule; "when an email arrives" describes what happens upstream.
    # The trigger step of the plan carries the trigger requirement.
    # When the primary statement implies *only* trigger wording ("… to the
    # Outlook support inbox" → ``trigger.receive_email``), fall through to
    # the requirement evidence instead of returning an unsatisfiable set.
    if kind == "action" and ops and ops <= set(_TRIGGER_OPS):
        ops = set()

    if not ops:
        # Secondary evidence: only the requirements the step claims to cover.
        # The operation axis (``step.operation``) is deliberately NOT used to
        # derive *required* capabilities: it is free text the planner wrote
        # ("create record" for a step that merely saves rows to a sheet), and
        # derived operations enter a HARD filter — a wrong phrase would block
        # the very node the intent names.  The axis still constrains nodes
        # that declare operation options (``_hard_filters``) and boosts
        # ranking elsewhere, where a mismatch cannot lock a step out.
        secondary: list[Any] = []
        if analysis is not None:
            for ref in getattr(step, "requirement_refs", None) or []:
                req = _requirement(analysis, ref)
                if req is not None:
                    secondary.append(getattr(req, "description", "") or "")
        ops |= operations_for_text(*secondary)

    if kind == "action":
        # Strip *after* the secondary evidence too: a requirement description
        # like "… to the Outlook support inbox" re-introduces the trigger op
        # the primary pass already dropped (X25's send step).
        ops -= set(_TRIGGER_OPS)
        # "File receipts into the expense sheet" / "log it in the issues
        # sheet": a filing head plus a sheet object IS a row write — without
        # it the lexical score prefers whatever node merely shares the object
        # ("Read spreadsheet" 0.95 vs "Add a row" 0.40, X28).
        intent_text = str(getattr(step, "intent", "") or "")
        if (
            _first_content_word(intent_text) in _SHEET_WRITE_HEADS
            and _SHEET_OBJECT_RE.search(" ".join(str(t) for t in primary).lower())
        ):
            ops.add("sheet.write")
        ops = _narrow_terminal_by_head(intent_text, ops)
    elif kind == "trigger":
        # A trigger's job is only *when* the run starts.  Reading wording in
        # its statement ("search Gmail for unread emails", M15) describes the
        # follow-up steps; requiring it of every trigger node would block the
        # schedule trigger the request schedules.
        ops &= set(_TRIGGER_OPS)
    elif kind == "condition":
        # A condition step only performs its test; action wording in the
        # statement describes what happens ON a branch, downstream of the
        # node — requiring it would block every branching node.
        ops &= set(_BRANCH_OPS)

    return frozenset(narrow_operations(ops))


def _requirement(analysis: Any, ref: str) -> Any | None:
    for group_name in ("actions", "conditions", "error_handling"):
        for req in getattr(analysis, group_name, None) or []:
            if getattr(req, "id", "") == ref:
                return req
    return None


def requirement_corpus(analysis: Any) -> list[str]:
    """Every plain-language string an analysis carries (the traceability corpus)."""
    if analysis is None:
        return []
    out: list[str] = [
        str(getattr(analysis, "workflow_name", "") or ""),
        str(getattr(analysis, "workflow_description", "") or ""),
        str(getattr(analysis, "trigger", None) and analysis.trigger.event or ""),
        str(getattr(analysis, "trigger", None) and analysis.trigger.source_app or ""),
        str(getattr(analysis, "trigger", None) and analysis.trigger.schedule or ""),
        *(getattr(analysis, "applications", None) or []),
        *(getattr(analysis, "transformations", None) or []),
        *(getattr(analysis, "data_requirements", None) or []),
        *(getattr(analysis, "required_outputs", None) or []),
        *(getattr(analysis, "must_confirm_with_user", None) or []),
        *(getattr(analysis, "assumptions", None) or []),
    ]
    for group_name in ("actions", "conditions", "error_handling"):
        for req in getattr(analysis, group_name, None) or []:
            for attr in ("description", "field", "value", "handling", "target_app", "source_app"):
                value = getattr(req, attr, None)
                if value:
                    out.append(str(value))
    return [line for line in out if line]


# --------------------------------------------------------------------------- #
# 7. provider policy
# --------------------------------------------------------------------------- #


def requested_provider(*texts: Any) -> str | None:
    """The AI provider the request explicitly asks for, if any."""
    corpus = normalise(" ".join(str(t) for t in texts if t))
    if not corpus:
        return None
    padded = f" {corpus} "
    for alias, provider in _PROVIDER_ALIASES:
        if f" {alias} " in padded:
            return provider
    return None


def provider_allows(entry: dict[str, Any], requested: str | None) -> bool:
    """Provider policy: default MUNTQ, third party only when explicitly asked."""
    provider = node_provider(entry)
    if provider is None:
        return True  # not an AI node — the policy does not apply
    return provider == (requested or DEFAULT_AI_APP)


def provider_note(entry: dict[str, Any], requested: str | None) -> str:
    provider = node_provider(entry) or "unknown"
    return (
        f"provider '{provider}' is not the requested provider "
        f"'{requested or DEFAULT_AI_APP}'"
    )


# --------------------------------------------------------------------------- #
# 8. typed outputs / inputs
# --------------------------------------------------------------------------- #


def _sample_value(sample: Any, path: str) -> Any:
    """Walk ``sampleOutput`` along a declared output path; ``None`` when absent."""
    if not isinstance(sample, dict) or not path:
        return None
    current: Any = sample
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _type_of_value(value: Any) -> str:
    if isinstance(value, bool):
        return BOOLEAN
    if isinstance(value, (int, float)):
        return NUMBER
    if isinstance(value, list):
        if value and all(isinstance(v, dict) for v in value):
            return ROWS
        return OBJECT
    if isinstance(value, dict):
        return OBJECT
    if isinstance(value, str):
        if _ISO_RE.match(value.strip()):
            return TIMESTAMP
        return TEXT
    return UNKNOWN


_LEAF_RULES: tuple[tuple[str, str], ...] = (
    # exact leaf names first
    ("id", ID),
    ("url", ID),
    ("uri", ID),
    ("link", ID),
    ("draft", BOOLEAN),
    ("schema valid", BOOLEAN),
    ("schemavalid", BOOLEAN),
    ("has attachments", BOOLEAN),
    ("valid", BOOLEAN),
    ("pages", NUMBER),
    ("size bytes", NUMBER),
    ("row_number", NUMBER),
    ("row number", NUMBER),
    ("count", NUMBER),
    ("attachments", NUMBER),
    ("confidence", NUMBER),
    ("timestamp", TIMESTAMP),
    ("received", TIMESTAMP),
    ("submitted", TIMESTAMP),
    ("runat", TIMESTAMP),
)

_LEAF_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("id", ID),
    ("url", ID),
    ("at", TIMESTAMP),
    ("time", TIMESTAMP),
    ("date", TIMESTAMP),
    ("rows", ROWS),
    ("items", ROWS),
    ("records", ROWS),
    ("count", NUMBER),
    ("number", NUMBER),
    ("size", NUMBER),
    ("pages", NUMBER),
)


def _type_of_leaf(path: str) -> str | None:
    leaf = path.split(".")[-1]
    key = re.sub(r"[^a-z0-9]+", " ", leaf.lower()).strip()
    compact = key.replace(" ", "")
    if key in _LEAF_RULES:
        return _LEAF_RULES[key]
    for suffix, value in _LEAF_SUFFIXES:
        if compact.endswith(suffix) and len(compact) > len(suffix):
            return value
    if compact.endswith("valid") or compact.startswith("is"):
        return BOOLEAN
    return None


def _type_of_description(text: str) -> str | None:
    lowered = normalise(text)
    if not lowered:
        return None
    if "whether" in lowered or lowered.startswith("true when"):
        return BOOLEAN
    if "timestamp" in lowered or "iso timestamp" in lowered or lowered.startswith("when "):
        return TIMESTAMP
    if "how many" in lowered or "number of" in lowered or "row number" in lowered:
        return NUMBER
    if "id of" in lowered or lowered.startswith("id ") or "its id" in lowered:
        return ID
    if "one row" in lowered or "every row" in lowered or "the row" in lowered:
        return ROWS
    if "rows" in lowered and "file" in lowered:
        return ROWS
    return None


def output_type(entry: dict[str, Any], path: str) -> str:
    """Infer the value type of one declared output path.

    ``sampleOutput`` wins (it is the catalog's own evidence), then the leaf
    name, then the output description; ``UNKNOWN`` when nothing says.
    """
    if not path:
        return UNKNOWN
    sample = _sample_value(entry.get("sampleOutput"), path)
    if sample is not None:
        return _type_of_value(sample)
    leaf = _type_of_leaf(path)
    if leaf:
        return leaf
    for spec in entry.get("outputs") or []:
        if isinstance(spec, dict) and spec.get("path") == path:
            described = _type_of_description(str(spec.get("description") or ""))
            if described:
                return described
    return UNKNOWN


def output_types(entry: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in entry.get("outputs") or []:
        if isinstance(spec, dict) and spec.get("path"):
            out[str(spec["path"])] = output_type(entry, str(spec["path"]))
    return out


#: Keys that hold a *location of rows/an object*, never a scalar value.
_ROWS_KEYS = frozenset({"rowsFrom", "tableFrom", "approvalFields"})

#: Keys that hold a single identifier/address/value — never a table or object.
_SCALAR_KEYS = frozenset({
    "to", "cc", "bcc", "replyTo", "senderName", "subject", "messageId",
    "notifyEmail", "url", "endpointUrl", "redirectUrl", "odataService",
    "entitySet", "spreadsheetId", "sheetName", "path", "fileName",
    "servicePath", "tokenHeader", "ipAllowlist", "labels", "binaryField",
    "attachmentFields", "attachmentKey", "recordKey", "outputField",
    "rowNumber", "limit", "amount", "into", "field", "columns", "file",
    "sourceText", "input", "apiKeyName", "basicUser", "oauthTokenUrl",
    "oauthClientId", "oauthScope", "catalogFile",
})


def input_type_class(entry: dict[str, Any], key: str) -> str:
    """``rows`` / ``scalar`` / ``free`` for one catalog input key."""
    if key in _ROWS_KEYS:
        return CLASS_ROWS
    if key in _SCALAR_KEYS:
        return CLASS_SCALAR
    return CLASS_FREE


def types_compatible(source_type: str, expected: str) -> bool:
    """Can an output of ``source_type`` be mapped into an input of ``expected``?"""
    if expected == CLASS_FREE:
        return True
    if source_type == UNKNOWN:
        return True  # nothing proves a mismatch — only a proven one blocks
    if expected == CLASS_ROWS:
        return source_type in STRUCTURED_TYPES
    if expected == CLASS_SCALAR:
        return source_type in SCALAR_TYPES
    return True


# --------------------------------------------------------------------------- #
# 9. condition operands
# --------------------------------------------------------------------------- #

NUMERIC_OPERATORS = frozenset({"is greater than", "is less than"})
TEXT_OPERATORS = frozenset({
    "contains", "does not contain", "starts with", "ends with",
})
COMPARISON_OPERATORS = frozenset({
    "is equal to", "is not equal to", "is greater than", "is less than",
})
_BOOLEAN_LITERALS = frozenset({"true", "false", "yes", "no", "on", "off"})
_VALUELESS = frozenset({"is empty", "is not empty"})


def _is_number(value: Any) -> bool:
    try:
        float(str(value).strip())
    except (TypeError, ValueError):
        return False
    return True


def operand_problem(left_type: str, operator: str, right: Any = None) -> str | None:
    """Why ``(left_type, operator, right)`` cannot be evaluated — ``None`` when fine.

    ``UNKNOWN`` never blocks: an untypeable output is reported elsewhere, and a
    false rejection would silently drop a working branch rule.
    """
    op = str(operator or "").strip().lower()
    if not op or op in _VALUELESS:
        return None
    if left_type == UNKNOWN:
        return None

    if op in NUMERIC_OPERATORS:
        if left_type != NUMBER:
            return (
                f"'{op}' needs a numeric output, but the tested path is "
                f"{left_type}"
            )
        if right not in (None, "") and not _is_number(right):
            return f"'{op}' needs a number on the right, got {right!r}"
        return None

    if op in TEXT_OPERATORS:
        if left_type in (OBJECT, ROWS, BOOLEAN):
            return f"'{op}' needs a text value, but the tested path is {left_type}"
        return None

    if op in ("is equal to", "is not equal to"):
        text = str(right if right is not None else "").strip().lower()
        if left_type == BOOLEAN:
            if text and text not in _BOOLEAN_LITERALS:
                return (
                    f"'{op}' tests a boolean output but the comparison value "
                    f"{right!r} is not a boolean"
                )
            return None
        if left_type == NUMBER:
            if text and not _is_number(text):
                return (
                    f"'{op}' tests a numeric output but the comparison value "
                    f"{right!r} is not a number"
                )
            return None
        if left_type in (OBJECT, ROWS):
            return (
                f"'{op}' cannot compare a whole {left_type}; test one of its "
                "fields instead"
            )
        if text in _BOOLEAN_LITERALS:
            return (
                f"'{op}' tests a {left_type} output but the comparison value "
                f"{right!r} is a boolean"
            )
        return None

    return None
