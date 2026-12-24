"""Rebuild examples/library.json from the manual prompts and workflow JSONs.

    python -m app.Workflow_generation.tools.build_examples app/existing_workflows

Add a manual workflow and its prompt, run this, and the model learns from it.
"""

from __future__ import annotations

import html
import json
import re
import sys
import zipfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from engine.catalog import Catalog  # noqa: E402
from engine.compiler import Compiler  # noqa: E402
from engine.decompiler import decompile, scrub  # noqa: E402
from engine.normalize import normalize  # noqa: E402
from tools.authored import EXAMPLES as AUTHORED  # noqa: E402
from engine.validator import intent_gaps, validate  # noqa: E402

#: docx prompt number -> JSON file number, where they differ (None = no usable pair).
MORE_MAP = {3: None, 10: None, 16: None, 17: 16, 18: 17, 19: 18, 20: 19}
#: Where a manual export deliberately differs from its prompt, word the prompt
#: to match the export so the example does not teach a wrong lesson.
PROMPT_FIXES = {
    "more-8": ("When a survey form is submitted", "When a survey submission arrives on a webhook"),
    "more-23": ("When a contract PDF is submitted through the form", "When a contract PDF arrives by Outlook email"),
    "more-26": ("reply to that same thread with the summary", "email the summary back to the sender"),
    "more-27": ("is uploaded through the form", "is posted to a webhook"),
    "more-29": ("is submitted through the form", "is posted to a webhook"),
}
#: (example id, step id) -> config corrections where the export holds test values.
SPEC_FIXES = {
    ("more-17", "retry-wait"): {"waitMinutes": "10"},
    ("more-1", "normalize-tier"): {"jsCode":
        "return $input.all().map((item) => {\n"
        "  const tier = String(item.json.accountTier ?? '').toLowerCase();\n"
        "  const bucket = tier === 'gold' || tier === 'silver' ? tier : 'manual';\n"
        "  return { json: { ...item.json, TierBucket: bucket } };\n"
        "});"},
    ("more-1", "crm-tier"): {"url": "https://api.example.com/customers/{{node:order-webhook/Body.customerId}}",
                             "includeResponse": False},
}


def apply_fixes(example_id: str, step) -> None:
    if isinstance(step, dict):
        fix = SPEC_FIXES.get((example_id, step.get("id")))
        if fix:
            step["config"] = {**step.get("config", {}), **fix}
        for value in step.values():
            apply_fixes(example_id, value)
    elif isinstance(step, list):
        for value in step:
            apply_fixes(example_id, value)


def paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    out = []
    for block in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        out.append(html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", block, re.S))).strip())
    return [p for p in out if p]


def numbered_prompts(path: Path) -> dict[int, tuple[str, str]]:
    found: dict[int, tuple[str, str]] = {}
    lines = paragraphs(path)
    for title, body in zip(lines, lines[1:]):
        match = re.match(r"^(\d+)\s*[.\u2014-]", title)
        if match and len(body) > 60:
            found[int(match.group(1))] = (title, body)
    return found


def pairs(root: Path):
    for prefix, folder, docx, mapping in (
        ("more", "More Workflows", "More workflows.docx", MORE_MAP),
        ("diverse", "10_Diverse_Workflows", "10_Diverse_Workflow_Prompts.docx", {}),
    ):
        for number, (title, prompt) in sorted(numbered_prompts(root / folder / docx).items()):
            target = mapping.get(number, number)
            if target is None:
                continue
            files = [p for p in (root / folder).glob("*.json*")
                     if re.match(rf"^0*{target}-", p.name)]
            if files:
                yield f"{prefix}-{number}", title, prompt, sorted(files)[0]


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else PACKAGE.parent / "existing_workflows")
    catalog = Catalog(PACKAGE / "node_catalog" / "nodes-catalog.json").ensure_loaded()
    library = []
    for example_id, title, prompt, path in pairs(root):
        if example_id in PROMPT_FIXES:
            old, new = PROMPT_FIXES[example_id]
            prompt = prompt.replace(old, new)
        spec = decompile(json.loads(path.read_text(encoding="utf-8-sig")))
        apply_fixes(example_id, spec)
        spec, _ = normalize(spec, prompt, catalog)  # the library must obey the same rules as the output
        compiled = validate(Compiler(catalog).compile(json.loads(json.dumps(spec))), prompt)
        problems = [e.message for e in compiled.errors] + intent_gaps(prompt, compiled.workflow)
        if problems:
            print(f"skipped {example_id} ({path.name}): {problems[0]}")
            continue
        library.append({"id": example_id, "title": scrub(title), "prompt": scrub(prompt), "spec": spec})
    for number, (prompt, spec) in enumerate(AUTHORED, 1):
        spec, _ = normalize(json.loads(json.dumps(spec)), prompt, catalog)
        compiled = validate(Compiler(catalog).compile(json.loads(json.dumps(spec))), prompt)
        problems = [e.message for e in compiled.errors] + intent_gaps(prompt, compiled.workflow)
        if problems:
            print(f"skipped authored-{number}: {problems[0]}")
            continue
        library.append({"id": f"authored-{number}", "title": spec["name"], "prompt": prompt, "spec": spec})
    target = PACKAGE / "examples" / "library.json"
    target.write_text(json.dumps(library, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(library)} examples to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
