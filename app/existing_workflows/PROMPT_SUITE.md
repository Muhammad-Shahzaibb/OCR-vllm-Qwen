# Finalized Prompt Suite — Workflow Generation

Single source of truth for end-to-end prompts. Supersedes
`10_Diverse_Workflows/10_Diverse_Workflow_Prompts.docx` and `More workflows/More workflows.docx`
(those texts are reproduced here, with three catalog-safety edits marked ✎).

Every prompt below is satisfiable by the current node catalog
(`app/Workflow_generation/node_catalog/nodes-catalog.json`, 39 available nodes).
The three external-provider nodes (`openai.message-a-model`, `anthropic.message-a-model`,
`gemini.message-a-model`) are deliberately excluded — Muntq is the AI node for these tests.

Reference workflow JSONs: `10_Diverse_Workflows/*.json` for D01–D10 (hand-exported),
`generated/` for M/X/N prompts (produced by the pipeline).

---

## Part A — D01–D10 (reference JSONs exist)

**D01 — Invoice Processing from Outlook** → outlook.message-received, muntq.ai-operation ×3, flow-control.if ×2, sap.create-record, transform.edit-fields, google-sheets.add-row ×2
> Whenever a new email arrives in Outlook with a PDF attachment, use MUNTQ to classify the document as an CV/Resume, Purchase Order, or Other. If it is a purchase order, extract the PO number, vendor name, and date using MUNTQ. POST the data in to SAP and also save the extracted information as a new row in Google Sheets. If it is a CV/Resume, extract the candidate details like contact, experience and education. Save this data as a new row in Google sheets. Ignore other document types.

**D02 — Daily Sales Target Report** → schedule.every, google-sheets.get-data, code.run-code, flow-control.if, gmail.send-message ×2
> Every weekday at 8 AM, retrieve the latest sales records from Google Sheets. Use a Code node to calculate the total sales amount. If the total is greater than 100,000, send the sales manager an email saying the target was achieved. Otherwise, send an email reporting the actual sales amount and shortfall.

**D03 — Employee Leave Approval** → form.on-submit, flow-control.wait, flow-control.if, transform.edit-fields, google-sheets.add-row, gmail.send-message ×2
> Whenever someone submits a leave request through the platform's form, collect their name, email, department, leave dates, and reason. Send the request for approval using the approval feature. If approved, add the request to Google Sheets and notify the employee. If rejected, send the employee a rejection notification.

**D04 — Webhook Order Processing** → webhook.on-request, code.run-code, http.api-request, flow-control.if, gmail.send-message ×2
> Whenever a new order is received through a webhook, calculate the order total using a Code node. Send the order details to an external order API using an HTTP request. If the order is submitted successfully, send a confirmation email to the customer. Otherwise, notify the operations team.

**D05 — Support Email Classification** → outlook.message-received, muntq.ai-operation, flow-control.if ×2, gmail.send-message ×2, outlook.reply-email
> Whenever a new email arrives in Outlook, use MUNTQ to classify it as Technical, Billing, or General Inquiry. If it is technical, send a notification to the technical team. If it is billing-related, notify the finance team. For general inquiries, reply to the customer confirming receipt.

**D06 — Monthly Support Report** → schedule.every, google-sheets.get-data, code.run-code, google-sheets.create-spreadsheet, google-sheets.add-row, gmail.send-message
> At the end of each month, retrieve completed support records from Google Sheets. Use a Code node to calculate the total number of cases and average resolution time. Create a new Google spreadsheet, add the calculated results, and email the report to the support manager.

**D07 — Low Inventory Report** → schedule.every, http.api-request, code.run-code, transform.convert-to-file, gmail.send-message
> Every morning, retrieve inventory records from an external API. Use pagination to retrieve all available records. Find products with a quantity below 10, convert the results into a CSV file, and email the file to the purchasing team.

**D08 — Pending Order Status Update** → schedule.every, google-sheets.get-data, code.run-code, flow-control.if, google-sheets.update-row
> Every morning, retrieve order records from Google Sheets. Check which orders have a Pending status. If an order's amount is greater than 50,000, update its status to Requires Review. Otherwise, update it to Processing. Use the existing row number to update each record.

**D09 — Customer Feedback Analysis** → form.on-submit, muntq.ai-operation, google-sheets.add-row, flow-control.if, gmail.send-message
> Whenever a customer submits feedback through the platform's form, collect their name, email, rating, and comments. Use MUNTQ to classify the feedback as Positive, Neutral, or Negative and generate a short summary. Save the original feedback, category, and summary in Google Sheets. If the feedback is negative, send a notification to the support manager.

**D10 — Monthly Spreadsheet Export** → schedule.every, google-sheets.get-data, transform.convert-to-file, gmail.send-message, google-sheets.delete-sheet
> At the end of each month, retrieve records from the completed-import tab in Google Sheets. Convert the records into a CSV file and email it to the data owner. After the email is sent successfully, delete the temporary sheet while keeping the spreadsheet file and its other tabs intact.

---

## Part B — M01–M20 (from `More workflows.docx`, edited where marked)

**M01 — Priority Order Router with Parallel Fulfillment** → webhook.on-request, http.api-request, flow-control.router, sap.create-record, google-sheets.add-row, flow-control.approval, flow-control.join, gmail.send-message
> Whenever a new order is received through a webhook, fetch the customer's account tier from the external CRM API using an HTTP request. Use a Router to split the flow three ways on the account tier: gold-tier orders create a record in SAP for expedited processing, silver-tier orders add a row to the Google Sheets order log, and all other orders go for manual approval first. Merge the paths with a Join and send one summary email to the operations team.

**M02 — Hourly Survey Batch Loop** → schedule.every, google-sheets.get-data, flow-control.loop, muntq.ai-operation, google-sheets.add-row, flow-control.if, gmail.send-message
> Every hour, retrieve new survey responses from Google Sheets. Use a Loop node to process them in batches of 50. For each batch, run a MUNTQ AI operation to summarize the comments, add one summary row to the feedback workbook, and if any score in the batch is below 3, email the support lead about it.

**M03 — Delayed Approval with Wait** → form.on-submit, muntq.ai-operation, flow-control.approval, flow-control.wait, flow-control.if, google-sheets.add-row, gmail.send-message ×2
> Whenever someone submits a travel request through the platform's form, extract the requester's name, department, destination, and dates with MUNTQ. Send the request for approval using the approval feature, then use a Wait node to pause the run for 2 days before sending a reminder email to the approver. If approved, add the request to Google Sheets and notify the requester by email; if rejected, notify the requester with the rejection reason.

**M04 — Gmail Triage with Reply and Escalation** ✎ *("send a reply email to the sender" becomes "send an email to the sender" — Gmail has no reply node)* → gmail.message-received, muntq.ai-operation, flow-control.if ×2, gmail.send-message ×2, google-sheets.add-row, sap.create-record
> Whenever a new email arrives in Gmail, use MUNTQ to classify it as a question, complaint, or spam. For questions, send an email to the sender with the canned help-center answer and save the exchange as a row in Google Sheets. For complaints, send an email to the escalation manager and create a record in SAP for tracking. Ignore spam.

**M05 — Outlook Attachment Extract and Reply** → outlook.message-received, outlook.get-email, muntq.ai-operation, google-sheets.add-row, outlook.reply-email, flow-control.if, outlook.send-message
> Whenever a new email arrives in Outlook with an attachment, use Outlook to fetch the full message, extract the key dates and amounts with MUNTQ, and save the extracted fields as a row in Google Sheets. Reply to the sender confirming receipt. If the extracted amount is missing, send an email to the finance team instead of the reply.

**M06 — Nightly SAP Customer Sync** → schedule.every, sap.system, code.run-code, google-sheets.create-spreadsheet, google-sheets.add-row, sap.system, gmail.send-message
> Every night at 11 PM, read new customer records from SAP, compare them against the Google Sheets customer list using a Code node, create a new spreadsheet named "Credit Review Queue" for customers whose credit limit exceeds 50,000, and add those customers as rows in it. Update their review status in SAP through the OData service and email the finance controller a summary.

**M07 — Authenticated API Submission with CSRF** → schedule.every, http.csrf-token, http.api-request, flow-control.if, google-sheets.add-row, gmail.send-message
> Every 15 minutes, get a CSRF token from the partner portal, then use an HTTP request to submit the pending queue items to the protected endpoint. If the endpoint returns success, add a row to Google Sheets logging the submission; if it fails, email the integration team with the response code.

**M08 — Survey Split, Tag, and Aggregate** → form.on-submit, transform.split-out, muntq.ai-operation, transform.aggregate, transform.edit-fields, google-sheets.add-row
> When a survey form is submitted, split the ratings array into individual items with a Transform step, use a MUNTQ AI operation to tag each comment, then aggregate the items into the average rating per question, trim the result down to just the question text and average, and save one row per question to Google Sheets.

**M09 — Quarterly Export Lifecycle** → schedule.every, google-sheets.get-data, transform.convert-to-file, gmail.send-message, google-sheets.delete-spreadsheet
> At the end of each quarter, retrieve records from the completed-import tab in Google Sheets, convert the records into a CSV file, email the CSV file to the data owner, and then delete the entire temporary export spreadsheet file from Google Drive while keeping the source spreadsheet untouched.

**M10 — New Weekly Metrics Tab** → schedule.every, google-sheets.create-sheet, code.run-code, google-sheets.add-row
> Every Monday at 9 AM, create a new tab called "Weekly Metrics" inside the existing performance spreadsheet, calculate last week's totals with a Code node, and add the totals as a new row in that tab.

**M11 — Price Floor Correction** → schedule.every, google-sheets.get-data, flow-control.filter, google-sheets.update-row, gmail.send-message
> Every morning, retrieve product records from Google Sheets, filter to keep only products whose price is below the minimum advertised price, and update those rows to the corrected price using the existing row number. Email the category manager a list of the corrected products.

**M12 — Live HTTPS Status Feed Parsed by AI** → schedule.every, http.api-request, muntq.ai-operation, google-sheets.add-row, flow-control.if, gmail.send-message
> Every 30 minutes, fetch the latest incident updates from the live status page over HTTPS using an HTTP request, then use MUNTQ to parse the raw response text into structured fields — service name, severity, and affected region. Save each parsed incident as a row in Google Sheets, and if the severity is critical, email the on-call team immediately.

**M13 — MUNTQ-Drafted Support Responses** → form.on-submit, muntq.ai-operation ×2, gmail.send-message, flow-control.if, google-sheets.add-row
> Whenever a customer submits a support ticket through the form, extract the ticket text with MUNTQ, then use MUNTQ again to draft a suggested response and email the draft to the support agent for review. If the ticket is marked urgent, also add the row to the urgent-tickets sheet.

**M14 — MUNTQ Translation Digest** ✎ *(translation folded into an Extract step with instructions — the catalog's operation list is Extract · Classify · Summarize)* → schedule.every, google-sheets.get-data, muntq.ai-operation, google-sheets.add-row, gmail.send-message
> At 8 AM every weekday, retrieve new product reviews from Google Sheets, use MUNTQ to extract each review's text and translate any review that is not written in English into English, save the translated review as a new row in the translations sheet, and email a daily digest of the translations to the marketing team.

**M15 — Gmail Attachment Batch Classification** ✎ *(names the Gmail search node explicitly so it maps to gmail.get-email, not a Gmail trigger)* → schedule.every, gmail.get-email, muntq.ai-operation, transform.read-spreadsheet, google-sheets.add-row, gmail.send-message
> Every morning, use the Gmail node to search for unread emails from the last 24 hours that have attachments, run a MUNTQ AI operation to classify each attachment, and for attachments that are spreadsheets, use a Transform step to read the spreadsheet rows. Save each classification as a row in Google Sheets and send a summary email to the document control team.

**M16 — Weekly Regional Revenue Report** → schedule.every, google-sheets.get-data, transform.aggregate, muntq.ai-operation, transform.convert-to-file, gmail.send-message
> Every Friday at 5 PM, read this week's sales rows from Google Sheets, aggregate them into total revenue and order count per region with a Transform aggregate step, use MUNTQ to write a short narrative summary of the numbers, convert the summary table into a CSV file, and email it to the regional directors.

**M17 — Webhook Retry with Wait** → webhook.on-request, code.run-code, http.api-request, flow-control.if, flow-control.wait, google-sheets.update-row, gmail.send-message
> Whenever a webhook receives a shipment notification, validate the payload with a Code node and post it to the carrier API with an HTTP request. If the API call fails, use a Wait node to pause for 10 minutes and retry once; if it fails again, email the logistics team. On success, update the shipment row in Google Sheets.

**M18 — Lead Score Router with Merge** → form.on-submit, muntq.ai-operation, flow-control.router ×1(3 routes), google-sheets.add-row ×3, gmail.send-message ×2, flow-control.join, code.run-code
> When a lead form is submitted, use MUNTQ to score the lead from 0 to 100. Use a Router with three routes: score above 80 sends an email to sales and adds the lead to the hot-leads sheet, 50 to 80 adds the lead to the nurture sheet and sends a welcome email, below 50 only adds the lead to the cold-leads sheet. Merge the routes with a Join and finish with a Code node that logs the run summary.

**M19 — Sunday CRM Field Cleanup** → schedule.every, google-sheets.get-data, transform.edit-fields, google-sheets.update-row, gmail.send-message
> Every Sunday at midnight, retrieve customer records from Google Sheets, use a Transform step to mask the email addresses and trim the name fields, update the cleaned values back into the same rows using the row number, and email the data steward a count of the cleaned records.

**M20 — Support SLA Composite** → form.on-submit, muntq.ai-operation, flow-control.if, flow-control.approval, flow-control.wait, flow-control.join, code.run-code, google-sheets.add-row, gmail.send-message
> Whenever a customer submits a support case through the form, extract the case ID, severity, and description with MUNTQ. If severity is critical, send it for approval as an emergency fix, wait for the approval, then notify the on-call engineer by email; otherwise skip the approval. Join both paths, run a Code node to compute the SLA countdown, add the case with its countdown to Google Sheets, and finish the workflow.

---

## Part C — X21–X29 (one unique muntq.ai-operation each)

Each uses exactly one `muntq.ai-operation` node; the inputType × operation pair is unique across the set.

**X21 — File · Extract** → outlook.message-received, muntq.ai-operation, flow-control.if, google-sheets.add-row, outlook.send-message
> When a supplier emails a PDF purchase order, use Muntq AI to extract the PO number, supplier name, line items and total from the attachment. Add orders with a total above 5,000 as rows in Google Sheets, and route anything below that to a reviewer as a new Outlook email instead.

**X22 — File · Classify** → outlook.message-received, muntq.ai-operation, flow-control.router, google-sheets.add-row ×2, flow-control.if, outlook.send-message
> When a PDF attachment arrives in the Outlook inbox, have Muntq AI work out whether it is an invoice, a purchase order or a receipt. Send invoices to the accounts-payable sheet and purchase orders to the procurement sheet, and if the confidence is low, email the label to the account manager for a second look.

**X23 — File · Summarize** → form.on-submit, muntq.ai-operation, flow-control.approval, outlook.send-message
> When a contract PDF is submitted through the form, ask Muntq AI for a short summary of the contract, pause until a manager opens the approval link, and once approved send the summary to the legal team with Outlook — reject it and nothing is sent.

**X24 — Text · Extract** → gmail.message-received, muntq.ai-operation, transform.split-out, google-sheets.add-row
> When a Gmail message arrives, take the body of the email and use Muntq AI to extract the order details — customer name, delivery date and the line items as a list. Split the line items out so each item becomes its own row in Google Sheets, carrying the customer name along with it.

**X25 — Text · Classify** → webhook.on-request, muntq.ai-operation, flow-control.filter, outlook.send-message
> When a webhook receives a customer message, have Muntq AI label it as a complaint, a compliment or a question with its confidence. Let only the complaints through to the support inbox as an Outlook email, and drop the rest so they never reach a human.

**X26 — Text · Summarize** → schedule.every, outlook.get-email, muntq.ai-operation, outlook.reply-email, google-sheets.add-row
> Every morning at 9 am, fetch the newest unread email, have Muntq AI summarize its body in three sentences, reply to that same thread with the summary, and also append the date and the summary text as a row in a running digest sheet.

**X27 — Image · Extract** → form.on-submit, muntq.ai-operation, flow-control.if, google-sheets.add-row
> When a photo of a business card is uploaded through the form, use Muntq AI to extract the name, job title, phone number and email address. Store complete cards straight in Google Sheets, but if any field comes back empty, write the row with a NEEDS FOLLOW-UP flag instead so someone can fill the gaps.

**X28 — Image · Classify** → gmail.message-received, muntq.ai-operation, flow-control.router, google-sheets.add-row ×2
> When an image arrives in Gmail, have Muntq AI decide whether it is a receipt, a product photo or a screenshot with a confidence score. File receipts into the expense sheet and product photos into the catalogue sheet, and ignore screenshots entirely rather than storing them.

**X29 — Image · Summarize** → form.on-submit, muntq.ai-operation, flow-control.if, outlook.send-message, google-sheets.add-row
> When an equipment inspection photo is submitted through the form, ask Muntq AI to describe what the image shows in a short paragraph. If the description mentions damage or a fault, alert maintenance with a new Outlook email and log it in the issues sheet; otherwise just append the description to the inspection log.

---

## Part D — N30–N31 (added to close the last coverage gaps)

**N30 — SAP record lookup by key** → form.on-submit, sap.get-record, flow-control.if, google-sheets.add-row, gmail.send-message
> When a support agent submits a customer ID through the form, read that one customer record from SAP by its key, and if the credit limit is above 50,000 add the customer to the credit-review sheet in Google Sheets and email the finance controller; otherwise just record that the customer was checked.

**N31 — Gmail message search mid-flow** → webhook.on-request, gmail.get-email, flow-control.if, google-sheets.add-row, gmail.send-message
> When a new order arrives through the webhook, use the Gmail node to search for the latest unread email from that customer with the subject "Order confirmation", save the message ID, sender and subject as a row in Google Sheets, and if no matching email is found, notify the operations team.

---

## Coverage — all 36 non-provider available nodes

| Node | Prompts |
|---|---|
| code.run-code | D02 D04 D06 D07 D08 M06 M10 M17 M18 M20 |
| flow-control.approval | M01 M03 M20 X23 |
| flow-control.filter | M11 X25 |
| flow-control.if | D01 D02 D03 D04 D05 D09 M02 M03 M04 M05 M07 M12 M13 M17 M20 N30 N31 X21 X22 X27 X29 |
| flow-control.join | M01 M18 M20 |
| flow-control.loop | M02 |
| flow-control.router | M01 M18 X22 X28 |
| flow-control.wait | D03 M03 M17 M20 |
| form.on-submit | D03 D09 M03 M08 M13 M18 M20 N30 X23 X27 X29 |
| gmail.get-email | M15 N31 |
| gmail.message-received | M04 X24 X28 |
| gmail.send-message | D02 D03 D04 D05 D06 D07 D09 D10 M01 M02 M03 M04 M06 M07 M09 M11 M12 M13 M14 M15 M16 M17 M18 M19 M20 N30 N31 |
| google-sheets.add-row | D01 D03 D06 D09 M01 M02 M03 M04 M05 M06 M07 M08 M10 M12 M13 M14 M15 M18 M20 N30 N31 X21 X22 X24 X26 X27 X28 X29 |
| google-sheets.create-sheet | M10 |
| google-sheets.create-spreadsheet | D06 M06 |
| google-sheets.delete-sheet | D10 |
| google-sheets.delete-spreadsheet | M09 |
| google-sheets.get-data | D02 D06 D08 D10 M02 M09 M11 M14 M16 M19 |
| google-sheets.update-row | D08 M11 M17 M19 |
| http.api-request | D04 D07 M01 M07 M12 M17 |
| http.csrf-token | M07 |
| muntq.ai-operation | D01 D05 D09 M02 M03 M04 M05 M08 M12 M13 M14 M15 M16 M18 M20 X21 X22 X23 X24 X25 X26 X27 X28 X29 |
| outlook.get-email | M05 X26 |
| outlook.message-received | D01 D05 M05 X21 X22 |
| outlook.reply-email | D05 M05 X26 |
| outlook.send-message | M05 X21 X22 X23 X25 X29 |
| sap.create-record | D01 M01 M04 |
| sap.get-record | N30 |
| sap.system | M06 |
| schedule.every | D02 D06 D07 D08 D10 M02 M06 M07 M09 M10 M11 M12 M14 M15 M16 M19 X26 |
| transform.aggregate | M08 M16 |
| transform.convert-to-file | D07 D10 M09 M16 |
| transform.edit-fields | D01 D03 M08 M19 |
| transform.read-spreadsheet | M15 |
| transform.split-out | M08 X24 |
| webhook.on-request | D04 M01 M17 N31 X25 |

Excluded by design: `openai.message-a-model`, `anthropic.message-a-model`, `gemini.message-a-model`.
