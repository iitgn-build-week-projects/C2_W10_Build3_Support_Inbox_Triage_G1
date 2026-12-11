# Product requirements: support inbox triage for the bank

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Data and Evaluation Owner | Two teammates | v1, 7 Dec 2026 | Pending |

## T: Task. The problem in the client's money

The bank receives customer messages that must be read and sent to the correct department. Manual routing costs ₹12 per message, while a wrongly routed message costs another ₹40 to correct. A delayed fraud message has an additional assumed cost of ₹2,000. These cost figures are invented for teaching. Our system will classify every message into one of seven banking queues or send it to HUMAN for manual review.

**Users and their journey.** The customer sends a message. The triage system checks it and either routes it to a department or sends it to a human triage agent. Queue agents handle the message, the fraud desk handles fraud cases, and the operations lead monitors overall performance.

```mermaid
flowchart LR
  A[Customer sends message] --> B{Is it a banking message?}
  B -- No --> H[HUMAN review]
  B -- Yes --> C{Is it a fraud message?}
  C -- Yes --> F[Fraud desk]
  C -- No --> D{Is prediction reliable?}
  D -- Yes --> Q[Correct department queue]
  D -- No --> H
  Q --> E[Queue agent handles message]
  F --> E
  H --> E
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| Fraud message sent to a non-fraud queue | Customer may face delayed card protection | Extra assumed ₹2,000 | Customer stress and possible financial loss |
| Wrong ordinary queue | Customer waits longer; agents must move the message | ₹40 | Customer dissatisfaction |
| Out-of-scope message auto-routed | Customer may receive irrelevant help | No separate amount specified | Confusion and extra handling |
| Clear banking message sent to a person | Customer waits; triage agent does extra work | ₹12 manual handling | Delay and agent workload |

## I: Inputs. What you have and what you lack

- **Available data:** Banking77 contains banking-related messages, while CLINC150 provides out-of-scope examples. Field Sample A contains 360 messages from selected banking/card intents.
- **Biggest weakness:** These datasets may not fully represent the language, expressions, and customer issues of an Indian bank.
- **Field Sample B:** Our three teammates will collect 30 messages and label them twice. We will use this sample separately to test whether the system understands different wording. It will not be used for training.

## Scope and non-goals

- **In scope:** Classifying messages into seven queues, identifying fraud-related messages, sending uncertain messages to HUMAN, and measuring routing performance.
- **Not in scope this week:** Building a complete customer support chatbot; connecting the system to a real bank or processing actual transactions.

## Success measures linked to the client terms

| Client term | How we measure it | Our proposed validation target, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | Count wrong fraud routes | 0 wrong routes | `results/val/...json` |
| Out-of-scope messages auto-routed | Count out-of-scope messages sent to a queue | At most 8% | `results/val/...json` |
| Misroutes among auto-routed messages | Wrong routes ÷ all auto-routed messages | At most 2% | `results/val/...json` |
| Messages auto-routed | Auto-routed messages ÷ all messages | At least 75% | `results/val/...json` |
| Cost per 1,000 messages | Apply the client's cost model | Below ₹10,000 | `results/val/...json` |

Our validation targets are stricter than the client's limits to leave a safety margin before considering the system for use.

## A: Alternatives. Eliminated one at a time, with a number

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Keyword router | Uses predefined words and rules | Simple and easy to understand | May miss different wording | Validation misroutes and cost | Pending |
| TF-IDF + Logistic Regression | Learns from message words and labels | Can learn patterns from training data | May struggle with unfamiliar wording | Validation misroutes and cost | Pending |
| PyTorch text classifier | Neural network that learns message patterns | Can learn more complex patterns | Needs training and careful evaluation | Validation misroutes and cost | Pending |

## G: Guardrails. When the system refuses and hands over

- Empty message → HUMAN. Test with an empty input.
- Unclear or low-confidence prediction → HUMAN. Test with an uncertain message.
- Out-of-scope message → HUMAN. Test with a message unrelated to banking.
- Possible fraud message → FRAUD queue or HUMAN; never send it to an ordinary queue. Test with fraud examples.
- System failure or invalid input → HUMAN. Test with invalid input.

## E: Evidence that would change the decision

- If the system sends more fraud messages to the wrong queue than the allowed limit, we will not recommend shipping it. Measure on the frozen fraud test data.
- If more than the allowed number of out-of-scope messages are auto-routed, we will not recommend shipping it. Measure on the frozen out-of-scope test data.
- If misroutes, auto-routing rate, or estimated cost fail the client's limits, we will reconsider the model and its routing threshold. Measure on the frozen test data.

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Dataset does not represent Indian customer language | High | High | Evaluate separately on field samples | Data and Evaluation Owner |
| Data leakage gives misleading results | Medium | High | Keep fixed splits and run leak checks | Data and Evaluation Owner |
| Keyword router performs poorly on different wording | Medium | Medium | Test keyword rules on validation data and review mistakes | Baseline and Operating-Point Owner |
| Incorrect confidence threshold causes too many wrong routes | Medium | High | Compare thresholds and choose a suitable operating point using validation results | Baseline and Operating-Point Owner |
| Neural network overfits training data | Medium | High | Monitor training and validation loss; use a stopping rule | Neural Model Owner |
| Model does not learn useful patterns | Medium | High | Track loss for every epoch and review the loss curve | Neural Model Owner |
| Fraud messages are incorrectly classified | Medium | Very high | Evaluate fraud performance and apply fraud guardrails | Neural Model Owner |
| Cost calculation is incorrect or exceeds the target | Medium | High | Prepare and verify the cost chart using the client's cost model | Neural Model Owner |
| Field Sample B is not collected or labelled on time | Medium | Medium | Divide collection and labelling work among all three teammates | All three teammates |