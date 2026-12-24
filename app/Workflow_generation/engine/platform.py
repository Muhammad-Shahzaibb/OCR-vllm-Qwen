"""Platform behaviour the node catalog dump does not state.

Sources: the hand-exported reference workflows and ``app/node_catalog.py``
(the AI node's operation list per input type).  When the platform changes,
this is the file to edit; node ids, inputs and outputs still come from the
catalog at runtime.
"""

from __future__ import annotations

# AI work goes through MUNTQ only.
EXCLUDED_NODES = (
    "openai.message-a-model",
    "anthropic.message-a-model",
    "gemini.message-a-model",
)

BRANCHING = ("flow-control.if", "flow-control.router")
JOIN = "flow-control.join"
AI = "muntq.ai-operation"
MAIL_TRIGGERS = ("gmail.message-received", "outlook.message-received")
MAIL_SOURCES = {
    "gmail": ("gmail.message-received", "gmail.get-email"),
    "outlook": ("outlook.message-received", "outlook.get-email"),
}

OPERATORS = (
    "is equal to", "is not equal to", "contains", "does not contain",
    "starts with", "ends with", "is empty", "is not empty",
    "is greater than", "is less than",
    "is greater than or equal to", "is less than or equal to",
)
VALUELESS_OPERATORS = ("is empty", "is not empty")
OPERATOR_ALIASES = {
    "==": "is equal to", "=": "is equal to", "equals": "is equal to", "eq": "is equal to",
    "!=": "is not equal to", "not equals": "is not equal to",
    ">": "is greater than", "greater than": "is greater than",
    "<": "is less than", "less than": "is less than",
    ">=": "is greater than or equal to", "<=": "is less than or equal to",
    "not contains": "does not contain", "startswith": "starts with", "endswith": "ends with",
    "empty": "is empty", "not empty": "is not empty",
}

# inputType -> operation -> (required config keys, optional keys, result shape)
AI_OPERATIONS: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...], str]]] = {
    "File / attachment": {
        "Extract (with AI)": (("schema",), ("instruction", "attachmentKey"), "schema"),
        "Classify file (with AI)": ((), ("labels", "instruction", "attachmentKey"), "label"),
        "Summarize (with AI)": ((), ("instruction", "attachmentKey"), "text"),
        "Document Q&A": (("question",), ("attachmentKey",), "text"),
    },
    "Text": {
        "Extract (with AI)": (("sourceText", "schema"), ("instruction",), "schema"),
        "Classify text (with AI)": (("sourceText", "instruction"), ("labels",), "label"),
        "Rewrite (with AI)": (("sourceText", "style"), (), "text"),
    },
    "Image": {
        "Extract (with AI)": (("schema",), ("instruction", "attachmentKey"), "schema"),
        "Analyze (with AI)": ((), ("instruction", "attachmentKey"), "text"),
        "OCR (raw text)": ((), ("attachmentKey",), "text"),
    },
}

_POLL = {
    "pollMode": "Every Minute", "pollHour": "9", "pollMinute": "0",
    "pollWeekday": "Monday", "pollDayOfMonth": "1", "cron": "0 */2 * * *",
}
_SHEET = {"searchMethod": "Search by path", "drive": "My Drive", "spreadsheetId": ""}
_ROWS = {**_SHEET, "headers": "Yes", "headerRow": "A1:Z1", "limit": "1"}
_HTTP_AUTH = {"authType": "None", "options": [], "headers": [], "queryRows": []}

#: Full configuration a freshly exported node carries; the model only has to
#: supply the values that mean something for the request.
DEFAULTS: dict[str, dict] = {
    "schedule.every": {**_POLL, "pollMode": "Every Day", "cron": "0 9 * * *"},
    "webhook.on-request": {
        "method": "POST", "responseCode": "202 Accepted", "ignoreBots": True, "options": [],
        "ipAllowlist": "", "requireHeaders": [], "acceptFiles": False, "rawBody": False,
    },
    "form.on-submit": {
        "path": "", "title": "", "intro": "", "fields": [], "buttonLabel": "Submit",
        "afterSubmit": "Show a message", "message": "Thank you. We have got your answers.",
        "options": [],
    },
    "gmail.message-received": {
        **_POLL, "output": "Simplified", "outputFields": "id,subject,from,receivedDateTime",
        "maxEmails": "10", "includeSpamTrash": False, "labels": "INBOX", "search": "",
        "readStatus": "Unread emails only", "hasAttachment": False,
        "downloadAttachments": False, "markAsRead": False, "filters": [],
    },
    "outlook.message-received": {
        **_POLL, "triggerOn": "Message Received", "output": "Simplified",
        "outputFields": "id,subject,from,receivedDateTime", "maxEmails": "10",
        "folder": "Inbox", "readStatus": "Unread emails only", "sender": "", "subject": "",
        "hasAttachment": False, "includeAttachmentNames": True, "markAsRead": False,
        "downloadAttachments": False, "filters": [],
    },
    "gmail.get-email": {
        "target": "Search", "labels": "", "sender": "", "subject": "", "search": "",
        "readStatus": "Unread and read emails", "hasAttachment": False, "receivedAfter": "",
        "receivedBefore": "", "includeSpamTrash": False, "returnAll": False, "limit": "25",
        "downloadAttachments": False, "messageId": "",
    },
    "outlook.get-email": {
        "resource": "Message", "operation": "Get", "target": "From list", "messageId": "",
        "folder": "", "sender": "", "subject": "", "search": "",
        "readStatus": "Unread and read emails", "hasAttachment": False, "receivedAfter": "",
        "receivedBefore": "", "returnAll": False, "limit": "25",
        "downloadAttachments": False, "mimeContent": False,
    },
    "gmail.send-message": {
        "to": "", "subject": "", "emailType": "Text", "message": "", "options": [],
        "cc": "", "bcc": "", "replyTo": "", "senderName": "", "attachmentFields": "",
    },
    "outlook.send-message": {
        "to": "", "subject": "", "emailType": "HTML", "message": "", "options": [],
        "cc": "", "bcc": "", "replyTo": "", "attachmentFields": "", "saveAsDraft": False,
    },
    "gmail.reply-email": {
        "body": "", "emailType": "Text", "replyToSenderOnly": True, "options": [],
        "saveAsDraft": False, "attachmentFields": "",
    },
    "outlook.reply-email": {
        "body": "", "replyToSenderOnly": True, "options": [], "saveAsDraft": False,
        "messageId": "",
    },
    "google-sheets.get-data": {**_ROWS, "sheetName": "", "limit": "1000", "returnRows": "First rows"},
    "google-sheets.add-row": {**_ROWS, "sheetName": "", "values": []},
    "google-sheets.update-row": {**_ROWS, "sheetName": "", "rowNumber": "", "values": []},
    "google-sheets.create-spreadsheet": {"title": "", "firstSheetName": "Sheet1"},
    "google-sheets.create-sheet": {**_SHEET, "title": ""},
    "google-sheets.delete-sheet": {**_SHEET, "sheetName": ""},
    "google-sheets.delete-spreadsheet": {**_SHEET, "deleteMode": "Move to trash"},
    "http.api-request": {
        **_HTTP_AUTH, "method": "GET", "url": "", "bodyMode": "Key / Value",
        "timeoutSeconds": "30", "pagination": "No", "maxPages": "20",
    },
    "http.csrf-token": {**_HTTP_AUTH, "url": "", "tokenHeader": "X-CSRF-Token"},
    "sap.system": {
        "odataService": "", "entitySet": "", "operation": "Get records", "record": "",
        "recordKey": "", "options": [],
    },
    "sap.create-record": {
        "servicePath": "", "record": "", "options": [], "queryRows": [], "headers": [],
    },
    "sap.get-record": {"servicePath": "", "options": [], "queryRows": [], "headers": []},
    "code.run-code": {"mode": "Run Once for All Items", "language": "JavaScript"},
    "flow-control.filter": {"keep": "Matching items"},
    "flow-control.loop": {"carry": "A list of items", "batchSize": "50"},
    "flow-control.wait": {
        "waitMode": "For a time", "mode": "For a time", "waitDays": "0", "waitHours": "0",
        "waitMinutes": "5", "scheduleCadence": "Daily", "dailyTime": "12:00",
        "timezone": "UTC", "scheduleWeekdays": "Monday", "scheduleDayOfMonth": "1",
        "scheduleMonth": "January", "scheduleDay": "1",
    },
    "flow-control.approval": {
        "approvalScope": "Entire batch", "waitTab": "Approval", "notifyEmail": "",
        "approvalMessage": "", "approvalFields": "",
    },
    "transform.split-out": {"field": "", "include": "Element and parent fields"},
    "transform.edit-fields": {"keep": "Keep all input fields", "assignments": []},
    "transform.aggregate": {"mode": "All item data", "into": "Items"},
    "transform.convert-to-file": {
        "operation": "Convert to CSV", "fileName": "export", "columns": [], "options": [],
        "delimiter": "Comma (,)", "noHeaderRow": False, "addBom": False,
        "onePerItem": False, "outputField": "data",
    },
    "transform.read-spreadsheet": {"binaryField": "data", "sheetName": ""},
}

#: Keys the exports carry that the catalog does not declare.
EXTRA_KEYS: dict[str, tuple[str, ...]] = {
    AI: ("labels", "style", "attachmentKey"),
}
COMMON_KEYS = ("onError", "retryOnFail")
KV_KEYS = ("values", "bodyRows", "headers", "queryRows", "assignments", "columns", "requireHeaders")
JSON_TEXT_KEYS = ("schema", "record", "rawBody")

#: What later steps can read, where the catalog says less than the exports show.
OUTPUT_NOTES: dict[str, str] = {
    "schedule.every": "Schedule.RunAt, Schedule.Timestamp",
    "webhook.on-request": "Body.<field>, Headers, Query",
    "form.on-submit": "Form.<exact field label>",
    AI: "Intelligence.Result (schema op: Intelligence.Result.<property>; classify op: "
        "Intelligence.Result.label/.confidence/.reason; text op: Intelligence.Result itself), "
        "Intelligence.SchemaValid, Intelligence.FileName",
    "google-sheets.get-data": "Sheet_Data.<column>, Row_Number",
    "http.api-request": "the response record's own fields; with includeResponse=true: "
                        "Response.StatusCode, Response.Body",
    "code.run-code": "exactly the fields your script returns, e.g. {{node:id/Total}}",
    "transform.split-out": "the element's own fields, e.g. {{node:id/name}}",
    "transform.edit-fields": "the field names you assign",
    "flow-control.approval": "Approval.Decision ('approved' or 'rejected')",
}

#: Message fields a mail *trigger* provides; anything else (the body, recipients,
#: date) needs a get-email step.
TRIGGER_FIELDS = (
    "Id", "ThreadId", "ConversationId", "From", "Subject", "Labels", "Attachments",
    "Received", "HasAttachments", "bodyPreview", "receivedDateTime",
)
APP_NAMES = {
    "gmail": r"\bgmail\b|\bgoogle mail\b",
    "outlook": r"\boutlook\b|\boffice ?365\b|\bmicrosoft (?:365|mail)\b",
}
