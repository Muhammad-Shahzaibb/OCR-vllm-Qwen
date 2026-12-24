"""Hand-written (prompt, spec) pairs that fill gaps in the manual workflows.

``EXAMPLES`` teach the model (they go into the retrieval library).
``CHALLENGE`` is held out: it is only used by ``evaluate --suite challenge``.
Every spec here must compile with no errors; tests enforce that.
"""

from __future__ import annotations

import json


def schema(fields: dict) -> str:
    """{"name": "string", "n": "number", "skills": ["string"]} -> JSON Schema text."""
    def prop(kind):
        if isinstance(kind, list):
            return {"type": "array", "items": prop(kind[0])}
        if isinstance(kind, dict):
            return {"type": "object", "properties": {k: prop(v) for k, v in kind.items()}}
        if isinstance(kind, tuple):  # ("string", ["a", "b"]) -> enum
            return {"type": "string", "enum": kind[1]}
        return {"type": kind}
    return json.dumps({"type": "object", "properties": {k: prop(v) for k, v in fields.items()},
                       "required": list(fields)}, indent=2)


def ref(step: str, path: str) -> str:
    return "{{node:%s/%s}}" % (step, path)


def ai(step_id, name, inp, op, **config):
    return {"id": step_id, "node": "muntq.ai-operation", "name": name,
            "config": {"inputType": inp, "operation": op, **config}}


def step(step_id, node, name, **config):
    return {"id": step_id, "node": node, "name": name, **({"config": config} if config else {})}


def trig(step_id, node, name, **config):
    return step(step_id, node, name, **config)


def flow(name, trigger, *steps):
    return {"name": name, "trigger": trigger, "steps": list(steps)}


RESUME = {"candidateName": "string", "totalYearsOfExperience": "number", "latestDegree": "string",
          "certifications": "string", "pastEmployers": "string"}

EXAMPLES = [
    # Outlook attachment -> extract -> Excel file -> back by Outlook (no get-email, no Sheets)
    ("Read Outlook emails with the subject Resume. Using MUNTQ AI extract the candidate name, total years of "
     "professional experience, latest degree, certifications and past employers with positions from the attached "
     "resume. Save the data in an Excel file and send it to hr.team@gmail.com.",
     flow("Resume extraction to Excel",
          trig("resume-email", "outlook.message-received", "Resume email", subject="Resume", hasAttachment=True,
               downloadAttachments=True, pollMode="Every Minute"),
          ai("extract-resume", "Extract candidate details", "File / attachment", "Extract (with AI)",
             schema=schema(RESUME),
             instruction="Extract the candidate's name, total years of professional experience as a number, latest "
                         "degree, certifications as a comma-separated string and past employers with positions as "
                         "a semicolon-separated string 'Employer (Position)'."),
          step("excel", "transform.convert-to-file", "Create the Excel file", operation="Convert to Excel",
               fileName="resume-data",
               columns=[["Candidate", ref("extract-resume", "Intelligence.Result.candidateName")],
                        ["Years of experience", ref("extract-resume", "Intelligence.Result.totalYearsOfExperience")],
                        ["Latest degree", ref("extract-resume", "Intelligence.Result.latestDegree")],
                        ["Certifications", ref("extract-resume", "Intelligence.Result.certifications")],
                        ["Past employers", ref("extract-resume", "Intelligence.Result.pastEmployers")]]),
          step("send-excel", "outlook.send-message", "Send the Excel file", to="hr.team@gmail.com",
               subject="Resume data", message="The extracted resume data is attached.",
               attachmentFields="data"))),

    ("Whenever a Gmail message with a PDF invoice arrives, use MUNTQ AI to extract the vendor, invoice number, "
     "date and total, add them as a row in the Invoices sheet of Google Sheets and reply to the sender saying we "
     "received it.",
     flow("Gmail invoice to Sheets with reply",
          trig("invoice-mail", "gmail.message-received", "Invoice email", hasAttachment=True,
               downloadAttachments=True),
          ai("extract-invoice", "Extract invoice", "File / attachment", "Extract (with AI)",
             schema=schema({"vendor": "string", "invoiceNumber": "string", "invoiceDate": "string",
                            "total": "number"})),
          step("invoice-row", "google-sheets.add-row", "Add invoice row", sheetName="Invoices",
               values=[["Vendor", ref("extract-invoice", "Intelligence.Result.vendor")],
                       ["Invoice number", ref("extract-invoice", "Intelligence.Result.invoiceNumber")],
                       ["Date", ref("extract-invoice", "Intelligence.Result.invoiceDate")],
                       ["Total", ref("extract-invoice", "Intelligence.Result.total")]]),
          step("confirm", "gmail.reply-email", "Reply to sender",
               body="Thank you, we have received your invoice."))),

    ("When an Outlook email with a contract PDF arrives, have MUNTQ AI summarize the document and email the summary "
     "to legal@acme.com.",
     flow("Contract summary",
          trig("contract-mail", "outlook.message-received", "Contract email", hasAttachment=True,
               downloadAttachments=True),
          ai("summarize-contract", "Summarize contract", "File / attachment", "Summarize (with AI)",
             instruction="Summarize the key parties, obligations, dates and amounts."),
          step("send-summary", "outlook.send-message", "Email the summary", to="legal@acme.com",
               subject="Contract summary: {{node:contract-mail/Message.Subject}}",
               message=ref("summarize-contract", "Intelligence.Result")))),

    ("Watch the Gmail inbox for emails from billing@vendor.com. Read the email text, decide with MUNTQ AI whether it "
     "is urgent, and if it is urgent email oncall@acme.com, otherwise add it to the Billing Log sheet.",
     flow("Billing email triage",
          trig("billing-mail", "gmail.message-received", "Billing email", sender="billing@vendor.com"),
          step("read-billing", "gmail.get-email", "Read the email body", target="By ID",
               messageId=ref("billing-mail", "Message.Id")),
          ai("urgency", "Classify urgency", "Text", "Classify text (with AI)",
             sourceText=ref("read-billing", "Message.Body"), labels="urgent, normal",
             instruction="Classify whether the email needs action today (urgent) or not (normal)."),
          {"id": "is-urgent", "node": "flow-control.if", "name": "Is it urgent?",
           "when": [[ref("urgency", "Intelligence.Result.label"), "is equal to", "urgent"]],
           "then": [step("page-oncall", "gmail.send-message", "Email on-call", to="oncall@acme.com",
                         subject="Urgent billing email: {{node:billing-mail/Message.Subject}}",
                         message=ref("read-billing", "Message.Body"))],
           "else": [step("log-billing", "google-sheets.add-row", "Add to Billing Log", sheetName="Billing Log",
                         values=[["Subject", ref("billing-mail", "Message.Subject")],
                                 ["From", ref("billing-mail", "Message.From")]])]})),

    ("Every weekday at 8:30 read the Tasks sheet, keep only the rows where Status is Pending, turn them into a CSV "
     "file and email it to manager@acme.com.",
     flow("Weekday pending tasks CSV",
          trig("weekday-morning", "schedule.every", "Weekdays 8:30", pollMode="Custom (Cron)", cron="30 8 * * 1-5"),
          step("read-tasks", "google-sheets.get-data", "Read Tasks", sheetName="Tasks", limit="1000"),
          step("only-pending", "flow-control.filter", "Keep pending",
               when=[[ref("read-tasks", "Sheet_Data.Status"), "is equal to", "Pending"]]),
          step("tasks-csv", "transform.convert-to-file", "Create CSV", operation="Convert to CSV",
               fileName="pending-tasks"),
          step("send-tasks", "gmail.send-message", "Email the CSV", to="manager@acme.com",
               subject="Pending tasks", message="The pending tasks are attached.", attachmentFields="data"))),

    ("When an order is posted to a webhook with customerEmail and amount: if the amount is over 5000 ask for "
     "approval by finance@acme.com and, once approved, create the order in SAP; otherwise just add it to the Orders "
     "sheet.",
     flow("Order approval",
          trig("order-hook", "webhook.on-request", "Order webhook"),
          {"id": "big-order", "node": "flow-control.if", "name": "Over 5000?",
           "when": [[ref("order-hook", "Body.amount"), "is greater than", "5000"]],
           "then": [step("finance-approval", "flow-control.approval", "Finance approval",
                         notifyEmail="finance@acme.com",
                         approvalMessage="Approve order for {{node:order-hook/Body.customerEmail}}?"),
                    {"id": "approved", "node": "flow-control.if", "name": "Approved?",
                     "when": [[ref("finance-approval", "Approval.Decision"), "is equal to", "approved"]],
                     "then": [step("sap-order", "sap.create-record", "Create SAP order",
                                   record='{"CustomerEmail": "{{node:order-hook/Body.customerEmail}}", '
                                          '"Amount": "{{node:order-hook/Body.amount}}"}')]}],
           "else": [step("order-row", "google-sheets.add-row", "Add to Orders", sheetName="Orders",
                         values=[["Email", ref("order-hook", "Body.customerEmail")],
                                 ["Amount", ref("order-hook", "Body.amount")]])]})),

    ("Create a form with name, email, request type (Billing, Technical, Other) and details. When it is submitted, "
     "classify the details with MUNTQ AI as bug, question or feature, save everything to the Requests sheet and "
     "email the requester a confirmation.",
     flow("Request form intake",
          trig("request-form", "form.on-submit", "Request form", title="Support request",
               fields=[{"label": "Name", "type": "Short text"}, {"label": "Email", "type": "Email"},
                       {"label": "Request type", "type": "Dropdown", "options": ["Billing", "Technical", "Other"]},
                       {"label": "Details", "type": "Long text"}]),
          ai("classify-request", "Classify the request", "Text", "Classify text (with AI)",
             sourceText=ref("request-form", "Form.Details"), labels="bug, question, feature",
             instruction="Classify the request."),
          step("request-row", "google-sheets.add-row", "Save request", sheetName="Requests",
               values=[["Name", ref("request-form", "Form.Name")], ["Email", ref("request-form", "Form.Email")],
                       ["Type", ref("request-form", "Form.Request type")],
                       ["Details", ref("request-form", "Form.Details")],
                       ["Category", ref("classify-request", "Intelligence.Result.label")]]),
          step("confirm-request", "gmail.send-message", "Confirm to requester",
               to=ref("request-form", "Form.Email"), subject="We received your request",
               message="Hello {{node:request-form/Form.Name}}, we received your request and will reply soon."))),

    ("When an Outlook email arrives with a receipt image attached, extract the merchant, date and total with MUNTQ AI "
     "and add them to the Expenses sheet.",
     flow("Receipt images to Expenses",
          trig("receipt-mail", "outlook.message-received", "Receipt email", hasAttachment=True,
               downloadAttachments=True),
          ai("extract-receipt", "Extract receipt", "Image", "Extract (with AI)",
             schema=schema({"merchant": "string", "date": "string", "total": "number"})),
          step("expense-row", "google-sheets.add-row", "Add expense", sheetName="Expenses",
               values=[["Merchant", ref("extract-receipt", "Intelligence.Result.merchant")],
                       ["Date", ref("extract-receipt", "Intelligence.Result.date")],
                       ["Total", ref("extract-receipt", "Intelligence.Result.total")]]))),

    ("Every 10 minutes call https://status.acme.com/api/health. If the request fails, email ops@acme.com.",
     flow("Health check alert",
          trig("every-ten", "schedule.every", "Every 10 minutes", pollMode="Every X minutes", pollMinute="10"),
          {"id": "health", "node": "http.api-request", "name": "Check health", "config": {
              "method": "GET", "url": "https://status.acme.com/api/health"},
           "on_error": [step("alert-ops", "gmail.send-message", "Email ops", to="ops@acme.com",
                             subject="Health check failed", message="The health endpoint did not respond.")]})),

    ("Every Monday at 9 fetch the open tickets from https://api.acme.com/tickets, split them into single tickets, keep "
     "only those with priority high and add each one to the Escalations sheet.",
     flow("Monday high-priority tickets",
          trig("monday-nine", "schedule.every", "Monday 9:00", pollMode="Every Week", pollWeekday="Monday",
               pollHour="9", pollMinute="0"),
          step("get-tickets", "http.api-request", "Fetch tickets", method="GET",
               url="https://api.acme.com/tickets"),
          step("split-tickets", "transform.split-out", "One item per ticket", field="tickets"),
          step("only-high", "flow-control.filter", "Only high priority",
               when=[[ref("split-tickets", "priority"), "is equal to", "high"]]),
          step("escalation-row", "google-sheets.add-row", "Add to Escalations", sheetName="Escalations",
               values=[["Ticket", ref("split-tickets", "id")], ["Title", ref("split-tickets", "title")]]))),

    ("When a Gmail email with a PDF arrives, ask the document 'What is the total amount due?' with MUNTQ AI and reply "
     "to the sender with the answer.",
     flow("PDF question and reply",
          trig("pdf-mail", "gmail.message-received", "PDF email", hasAttachment=True, downloadAttachments=True),
          ai("ask-total", "Ask for the total", "File / attachment", "Document Q&A",
             question="What is the total amount due?"),
          step("reply-total", "gmail.reply-email", "Reply with the answer",
               body="The total amount due is {{node:ask-total/Intelligence.Result}}."))),

    ("Customer feedback arrives in Outlook with subject Feedback. Read the email text, summarize it with MUNTQ AI in "
     "two sentences and email the summary to product@acme.com.",
     flow("Feedback summary",
          trig("feedback-mail", "outlook.message-received", "Feedback email", subject="Feedback"),
          step("read-feedback", "outlook.get-email", "Read the email text", target="By ID",
               messageId=ref("feedback-mail", "Message.Id")),
          ai("summarize-feedback", "Summarize feedback", "Text", "Rewrite (with AI)",
             sourceText=ref("read-feedback", "Message.Body"),
             style="Summarize the feedback in two sentences."),
          step("send-feedback", "outlook.send-message", "Email the summary", to="product@acme.com",
               subject="Feedback summary", message=ref("summarize-feedback", "Intelligence.Result")))),

    ("When a PDF arrives in Gmail, classify it with MUNTQ AI as invoice, contract or other. Email invoices to "
     "ap@acme.com and contracts to legal@acme.com; ignore other documents.",
     flow("PDF routing by type",
          trig("doc-mail", "gmail.message-received", "Document email", hasAttachment=True,
               downloadAttachments=True),
          ai("classify-doc", "Classify document", "File / attachment", "Classify file (with AI)",
             labels="invoice, contract, other"),
          {"id": "doc-router", "node": "flow-control.router", "name": "Route by type", "routes": [
              {"label": "Invoice", "when": [[ref("classify-doc", "Intelligence.Result.label"), "is equal to",
                                              "invoice"]],
               "steps": [step("to-ap", "gmail.send-message", "Email AP", to="ap@acme.com",
                              subject="Invoice received", message="A new invoice arrived.")]},
              {"label": "Contract", "when": [[ref("classify-doc", "Intelligence.Result.label"), "is equal to",
                                               "contract"]],
               "steps": [step("to-legal", "gmail.send-message", "Email legal", to="legal@acme.com",
                              subject="Contract received", message="A new contract arrived.")]}]})),

    ("On the first day of every month at 7:00 read the Sales sheet, add up the Amount column with code and email the "
     "total to cfo@acme.com using Outlook.",
     flow("Monthly sales total",
          trig("month-start", "schedule.every", "Monthly 7:00", pollMode="Every Month", pollDayOfMonth="1",
               pollHour="7", pollMinute="0"),
          step("read-sales", "google-sheets.get-data", "Read Sales", sheetName="Sales", limit="5000"),
          step("sum-sales", "code.run-code", "Add up Amount",
               jsCode="const total = $input.all().reduce((sum, item) => sum + Number(item.json.Sheet_Data?.Amount "
                      "?? item.json.Amount ?? 0), 0);\nreturn [{ json: { Total: total } }];"),
          step("send-total", "outlook.send-message", "Email the total", to="cfo@acme.com",
               subject="Monthly sales total", message="Total sales this month: {{node:sum-sales/Total}}"))),
]

CHALLENGE = [
    # the exact request that exposed the provider / extra-step mistakes, reworded
    ("Check Outlook for emails whose subject says Application. Pull the applicant's full name, highest qualification, "
     "years of work experience and the companies they worked for out of the attached CV with MUNTQ, put it in an "
     "Excel file and mail it to talent@gmail.com.",
     flow("Application CV to Excel",
          trig("application-mail", "outlook.message-received", "Application email", subject="Application",
               hasAttachment=True, downloadAttachments=True),
          ai("extract-cv", "Extract CV", "File / attachment", "Extract (with AI)",
             schema=schema({"fullName": "string", "highestQualification": "string", "yearsOfExperience": "number",
                            "companies": "string"})),
          step("cv-excel", "transform.convert-to-file", "Excel file", operation="Convert to Excel", fileName="cv",
               columns=[["Name", ref("extract-cv", "Intelligence.Result.fullName")]]),
          step("mail-excel", "outlook.send-message", "Mail the file", to="talent@gmail.com", subject="CV data",
               message="Attached.", attachmentFields="data"))),

    ("Look at my Gmail for messages from hr@partner.com with an attachment, extract the employee name and salary "
     "using MUNTQ intelligence, write both into a CSV file and send it back to finance@partner.com.",
     flow("Salary CSV",
          trig("hr-mail", "gmail.message-received", "HR email", sender="hr@partner.com", hasAttachment=True,
               downloadAttachments=True),
          ai("extract-salary", "Extract salary", "File / attachment", "Extract (with AI)",
             schema=schema({"employeeName": "string", "salary": "number"})),
          step("salary-csv", "transform.convert-to-file", "CSV", operation="Convert to CSV", fileName="salary"),
          step("send-csv", "gmail.send-message", "Send CSV", to="finance@partner.com", subject="Salary data",
               message="Attached.", attachmentFields="data"))),

    ("When Outlook receives a message with subject Refund, read its text, use MUNTQ AI to classify it as approve or "
     "reject, and reply to the sender with the decision.",
     flow("Refund decision reply",
          trig("refund-mail", "outlook.message-received", "Refund email", subject="Refund"),
          step("read-refund", "outlook.get-email", "Read the text", target="By ID",
               messageId=ref("refund-mail", "Message.Id")),
          ai("refund-label", "Classify refund", "Text", "Classify text (with AI)",
             sourceText=ref("read-refund", "Message.Body"), labels="approve, reject",
             instruction="Decide whether the refund should be approved or rejected."),
          step("refund-reply", "outlook.reply-email", "Reply with decision",
               body="Our decision: {{node:refund-label/Intelligence.Result.label}}"))),

    ("Each day at 6 pm read the Leads sheet and email me the rows where Score is above 80 as an Excel file via Gmail "
     "to me@acme.com.",
     flow("Daily hot leads",
          trig("six-pm", "schedule.every", "Daily 18:00", pollMode="Every Day", pollHour="18", pollMinute="0"),
          step("read-leads", "google-sheets.get-data", "Read Leads", sheetName="Leads", limit="1000"),
          step("hot-leads", "flow-control.filter", "Score above 80",
               when=[[ref("read-leads", "Sheet_Data.Score"), "is greater than", "80"]]),
          step("leads-excel", "transform.convert-to-file", "Excel", operation="Convert to Excel",
               fileName="hot-leads"),
          step("mail-leads", "gmail.send-message", "Email leads", to="me@acme.com", subject="Hot leads",
               message="Attached.", attachmentFields="data"))),

    ("A webhook receives a support ticket with title, severity and customerEmail. If severity is critical, email "
     "oncall@acme.com and add a row to the Critical sheet; if it is anything else just add a row to the Backlog sheet.",
     flow("Ticket by severity",
          trig("ticket-hook", "webhook.on-request", "Ticket webhook"),
          {"id": "critical", "node": "flow-control.if", "name": "Critical?",
           "when": [[ref("ticket-hook", "Body.severity"), "is equal to", "critical"]],
           "then": [step("page", "gmail.send-message", "Email on-call", to="oncall@acme.com",
                         subject="Critical ticket: {{node:ticket-hook/Body.title}}", message="See the Critical sheet."),
                    step("critical-row", "google-sheets.add-row", "Add to Critical", sheetName="Critical",
                         values=[["Title", ref("ticket-hook", "Body.title")]])],
           "else": [step("backlog-row", "google-sheets.add-row", "Add to Backlog", sheetName="Backlog",
                         values=[["Title", ref("ticket-hook", "Body.title")]])]})),

    ("When someone submits the newsletter form (email, topic) add them to the Subscribers sheet and send them a "
     "welcome email.",
     flow("Newsletter signup",
          trig("signup-form", "form.on-submit", "Newsletter form", title="Newsletter",
               fields=[{"label": "Email", "type": "Email"}, {"label": "Topic", "type": "Short text"}]),
          step("subscriber-row", "google-sheets.add-row", "Add subscriber", sheetName="Subscribers",
               values=[["Email", ref("signup-form", "Form.Email")], ["Topic", ref("signup-form", "Form.Topic")]]),
          step("welcome", "gmail.send-message", "Welcome email", to=ref("signup-form", "Form.Email"),
               subject="Welcome!", message="Thanks for subscribing to {{node:signup-form/Form.Topic}}."))),

    ("Every hour fetch https://api.acme.com/orders/new, split the orders out and post each one to SAP.",
     flow("Hourly orders to SAP",
          trig("hourly", "schedule.every", "Hourly", pollMode="Every Hour", pollMinute="0"),
          step("fetch-orders", "http.api-request", "Fetch new orders", method="GET",
               url="https://api.acme.com/orders/new"),
          step("split-orders", "transform.split-out", "One item per order", field="orders"),
          step("post-sap", "sap.create-record", "Create SAP order",
               record='{"OrderId": "{{node:split-orders/id}}", "Total": "{{node:split-orders/total}}"}'))),

    ("When a scanned ID card photo arrives in Gmail, read the text from the image with MUNTQ OCR and save it to the "
     "IDs sheet.",
     flow("ID card OCR",
          trig("id-mail", "gmail.message-received", "ID card email", hasAttachment=True, downloadAttachments=True),
          ai("id-ocr", "OCR the photo", "Image", "OCR (raw text)"),
          step("id-row", "google-sheets.add-row", "Save text", sheetName="IDs",
               values=[["Text", ref("id-ocr", "Intelligence.Result")]]))),

    ("When an Outlook email with subject Quote arrives, extract the product and quantity from its text with MUNTQ AI "
     "and add them to the Quotes sheet.",
     flow("Quote email to sheet",
          trig("quote-mail", "outlook.message-received", "Quote email", subject="Quote"),
          step("read-quote", "outlook.get-email", "Read the text", target="By ID",
               messageId=ref("quote-mail", "Message.Id")),
          ai("extract-quote", "Extract quote", "Text", "Extract (with AI)",
             sourceText=ref("read-quote", "Message.Body"), schema=schema({"product": "string", "quantity": "number"})),
          step("quote-row", "google-sheets.add-row", "Add quote", sheetName="Quotes",
               values=[["Product", ref("extract-quote", "Intelligence.Result.product")],
                       ["Quantity", ref("extract-quote", "Intelligence.Result.quantity")]]))),

    ("Every Friday at 4 pm read the Timesheets sheet and send a summary of hours per person to payroll@acme.com. "
     "Group it with code.",
     flow("Friday timesheet summary",
          trig("friday-four", "schedule.every", "Friday 16:00", pollMode="Every Week", pollWeekday="Friday",
               pollHour="16", pollMinute="0"),
          step("read-hours", "google-sheets.get-data", "Read Timesheets", sheetName="Timesheets", limit="5000"),
          step("group-hours", "code.run-code", "Hours per person",
               jsCode="const totals = {};\nfor (const item of $input.all()) {\n  const row = item.json.Sheet_Data ?? "
                      "item.json;\n  totals[row.Person] = (totals[row.Person] || 0) + Number(row.Hours || 0);\n}\n"
                      "return [{ json: { Summary: Object.entries(totals).map(([p, h]) => p + ': ' + h).join('\\n') } "
                      "}];"),
          step("mail-hours", "gmail.send-message", "Email payroll", to="payroll@acme.com",
               subject="Weekly hours", message=ref("group-hours", "Summary")))),

    ("When a purchase order PDF arrives in Outlook, extract the PO number and supplier. If the PO number is empty, "
     "email buyer@acme.com; otherwise add the PO to the PurchaseOrders sheet.",
     flow("PO check",
          trig("po-mail", "outlook.message-received", "PO email", hasAttachment=True, downloadAttachments=True),
          ai("extract-po", "Extract PO", "File / attachment", "Extract (with AI)",
             schema=schema({"poNumber": "string", "supplier": "string"})),
          {"id": "po-missing", "node": "flow-control.if", "name": "PO number missing?",
           "when": [[ref("extract-po", "Intelligence.Result.poNumber"), "is empty"]],
           "then": [step("tell-buyer", "outlook.send-message", "Email buyer", to="buyer@acme.com",
                         subject="PO without number", message="A purchase order arrived without a PO number.")],
           "else": [step("po-row", "google-sheets.add-row", "Add PO", sheetName="PurchaseOrders",
                         values=[["PO", ref("extract-po", "Intelligence.Result.poNumber")],
                                 ["Supplier", ref("extract-po", "Intelligence.Result.supplier")]])]})),

    ("Whenever a webhook fires, call https://api.acme.com/token for a CSRF token and then POST the body to "
     "https://api.acme.com/submit; email ops@acme.com if the submit fails.",
     flow("CSRF submit",
          trig("submit-hook", "webhook.on-request", "Submit webhook"),
          step("get-csrf", "http.csrf-token", "Get CSRF token", url="https://api.acme.com/token"),
          {"id": "post-submit", "node": "http.api-request", "name": "Submit", "config": {
              "method": "POST", "url": "https://api.acme.com/submit", "bodyMode": "Raw JSON",
              "rawBody": "{{node:submit-hook/Body}}"},
           "on_error": [step("tell-ops", "gmail.send-message", "Email ops", to="ops@acme.com",
                             subject="Submit failed", message="The submit call failed.")]})),
]
