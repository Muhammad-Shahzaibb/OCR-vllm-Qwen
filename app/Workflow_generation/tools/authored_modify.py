"""Worked edits shown to the model: (before spec, known problems, instruction, summary, after spec).

Every ``before`` and ``after`` must compile; ``before`` may carry the listed problems.
"""

from __future__ import annotations

import copy

from .authored import RESUME, ai, flow, ref, schema, step, trig


def _resume_flow():
    return flow(
        "Resume extraction to Excel",
        trig("resume-email", "outlook.message-received", "Resume email", subject="Resume", hasAttachment=True,
             downloadAttachments=True),
        ai("extract-resume", "Extract candidate details", "File / attachment", "Extract (with AI)",
           schema=schema(RESUME), instruction="Extract the candidate's details."),
        step("excel", "transform.convert-to-file", "Create the Excel file", operation="Convert to Excel",
             fileName="resume-data",
             columns=[["Candidate", ref("extract-resume", "Intelligence.Result.candidateName")]]),
        step("send-excel", "outlook.send-message", "Send the Excel file", to="hr@acme.com",
             subject="Resume data", message="Attached.", attachmentFields="data"))


def _invoice_flow():
    return flow(
        "Gmail invoice to Sheets with reply",
        trig("invoice-mail", "gmail.message-received", "Invoice email", hasAttachment=True, downloadAttachments=True),
        ai("extract-invoice", "Extract invoice", "File / attachment", "Extract (with AI)",
           schema=schema({"vendor": "string", "total": "number"})),
        step("invoice-row", "google-sheets.add-row", "Add invoice row", sheetName="Invoices",
             values=[["Vendor", ref("extract-invoice", "Intelligence.Result.vendor")],
                     ["Total", ref("extract-invoice", "Intelligence.Result.total")]]),
        step("confirm", "gmail.reply-email", "Reply to sender", body="Thank you, we received your invoice."))


def _order_flow():
    return flow(
        "Order intake",
        trig("order-hook", "webhook.on-request", "Order webhook"),
        step("order-row", "google-sheets.add-row", "Save order", sheetName="Orders",
             values=[["Email", ref("order-hook", "Body.customerEmail")], ["Amount", ref("order-hook", "Body.amount")]]),
        step("tell-finance", "gmail.send-message", "Email finance", to="finance@acme.com", subject="New order",
             message="Order from {{node:order-hook/Body.customerEmail}}"))


def _report_flow():
    return flow(
        "Weekday pending tasks CSV",
        trig("weekday-morning", "schedule.every", "Weekdays 8:30", pollMode="Custom (Cron)", cron="30 8 * * 1-5"),
        step("read-tasks", "google-sheets.get-data", "Read Tasks", sheetName="Tasks", limit="1000"),
        step("tasks-csv", "transform.convert-to-file", "Create CSV", operation="Convert to CSV", fileName="tasks"),
        step("send-tasks", "gmail.send-message", "Email the CSV", to="manager@acme.com", subject="Tasks",
             message="Attached.", attachmentFields="data"))


def _router_flow():
    return flow(
        "PDF routing by type",
        trig("doc-mail", "gmail.message-received", "Document email", hasAttachment=True, downloadAttachments=True),
        ai("classify-doc", "Classify document", "File / attachment", "Classify file (with AI)",
           labels="invoice, contract, other"),
        {"id": "doc-router", "node": "flow-control.router", "name": "Route by type", "routes": [
            {"label": "Invoice", "when": [[ref("classify-doc", "Intelligence.Result.label"), "is equal to", "invoice"]],
             "steps": [step("to-ap", "gmail.send-message", "Email AP", to="ap@acme.com", subject="Invoice",
                            message="A new invoice arrived.")]},
            {"label": "Contract", "when": [[ref("classify-doc", "Intelligence.Result.label"), "is equal to", "contract"]],
             "steps": [step("to-legal", "gmail.send-message", "Email legal", to="legal@acme.com", subject="Contract",
                            message="A new contract arrived.")]}]})


def _build() -> list[dict]:
    out = []

    # 1. insert a step in the middle
    before, after = _resume_flow(), _resume_flow()
    after["steps"].insert(1, step("candidate-row", "google-sheets.add-row", "Save to Candidates",
                                  sheetName="Candidates",
                                  values=[["Name", ref("extract-resume", "Intelligence.Result.candidateName")]]))
    out.append((before, [], "Also save each candidate to the Candidates sheet in Google Sheets.",
                "Added a Google Sheets step that saves each candidate right after the extraction.", after))

    # 2. remove a step
    before, after = _invoice_flow(), _invoice_flow()
    after["steps"] = [s for s in after["steps"] if s["id"] != "confirm"]
    out.append((before, [], "Don't reply to the sender any more.", "Removed the reply to the sender.", after))

    # 3. change settings
    before, after = _report_flow(), _report_flow()
    after["trigger"]["config"]["cron"] = "15 9 * * 1-5"
    after["trigger"]["name"] = "Weekdays 9:15"
    after["steps"][-1]["config"]["to"] = "cfo@acme.com"
    out.append((before, [], "Run it at 9:15 instead and send it to cfo@acme.com.",
                "Moved the schedule to 9:15 on weekdays and changed the recipient to cfo@acme.com.", after))

    # 4. wrap the later steps in an If
    before, after = _order_flow(), _order_flow()
    mail = after["steps"].pop()
    after["steps"].append({"id": "is-large", "node": "flow-control.if", "name": "Amount above 1000?",
                           "when": [[ref("order-hook", "Body.amount"), "is greater than", "1000"]], "then": [mail]})
    out.append((before, [], "Only email finance when the amount is above 1000.",
                "Email finance only when the amount is above 1000; saving the order is unchanged.", after))

    # 5. swap the mail app everywhere
    before, after = _invoice_flow(), _invoice_flow()
    after["trigger"] = trig("invoice-mail", "outlook.message-received", "Invoice email", hasAttachment=True,
                            downloadAttachments=True)
    after["steps"][-1] = step("confirm", "outlook.reply-email", "Reply to sender",
                              body="Thank you, we received your invoice.")
    out.append((before, [], "Use Outlook instead of Gmail.",
                "Switched the trigger and the reply from Gmail to Outlook.", after))

    # 6. fix reported problems
    broken = flow(
        "Contract summary",
        trig("contract-mail", "outlook.message-received", "Contract email", hasAttachment=True,
             downloadAttachments=True),
        ai("summarize-contract", "Summarize contract", "File / attachment", "Summarize (with AI)"),
        step("log-row", "google-sheets.add-row", "Log summary",
             values=[["Summary", ref("summarize-contract", "Intelligence.Result.summary")]]),
        step("send-summary", "outlook.send-message", "Email the summary", to="legal@acme.com", subject="Summary",
             message=ref("summarize-contract", "Intelligence.Result")))
    fixed = copy.deepcopy(broken)
    fixed["steps"][1]["config"]["sheetName"] = "Summaries"
    fixed["steps"][1]["config"]["values"] = [["Summary", ref("summarize-contract", "Intelligence.Result")]]
    out.append((broken, [
        "'log-row' (google-sheets.add-row) needs config.sheetName.",
        "'log-row' uses {{node:summarize-contract/Intelligence.Result.summary}}: this operation returns plain text; "
        "use Intelligence.Result with nothing after it."], "Fix the errors.",
        "Named the sheet 'Summaries' and read the summary text from Intelligence.Result.", fixed))

    # 7. add an error path
    before = flow(
        "Hourly ticket pull",
        trig("hourly", "schedule.every", "Hourly", pollMode="Every Hour", pollMinute="0"),
        step("get-tickets", "http.api-request", "Fetch tickets", method="GET", url="https://api.acme.com/tickets"),
        step("ticket-row", "google-sheets.add-row", "Save tickets", sheetName="Tickets",
             values=[["Raw", ref("get-tickets", "Response.Body")]]))
    after = copy.deepcopy(before)
    after["steps"][0]["on_error"] = [step("alert-ops", "gmail.send-message", "Email ops", to="ops@acme.com",
                                          subject="Ticket pull failed", message="The tickets API call failed.")]
    out.append((before, [], "If the API call fails, email ops@acme.com.",
                "Added an error path from the API call that emails ops@acme.com.", after))

    # 8. add a route and the label it depends on
    before, after = _router_flow(), _router_flow()
    after["steps"][0]["config"]["labels"] = "invoice, contract, purchase order, other"
    after["steps"][1]["routes"].append(
        {"label": "Purchase order",
         "when": [[ref("classify-doc", "Intelligence.Result.label"), "is equal to", "purchase order"]],
         "steps": [step("to-purchasing", "gmail.send-message", "Email purchasing", to="purchasing@acme.com",
                        subject="Purchase order", message="A new purchase order arrived.")]})
    out.append((before, [], "Send purchase orders to purchasing@acme.com.",
                "Added a 'purchase order' label and a Router route that emails purchasing@acme.com.", after))

    # 9. connect a loose step
    before = _invoice_flow()
    loose = step("late-row", "google-sheets.add-row", "Log vendor", sheetName="Vendors",
                 values=[["Vendor", ref("extract-invoice", "Intelligence.Result.vendor")]])
    after = _invoice_flow()
    after["steps"].insert(2, loose)
    out.append((before, [], "Connect the loose Sheets step right after the invoice row.",
                "Connected the loose 'Log vendor' step after the invoice row.", after, [[loose]]))
    return out


#: (before, problems, instruction, summary, after[, unattached])
EDITS = _build()
