
# External Synthetic Evaluation — v0.2

## Objective

Evaluate the frozen BERT + LoRA classifier on 60 additional
synthetic helpdesk tickets not included in the original
or expanded training datasets.

## Model Configuration

- Base model: bert-base-uncased
- Fine-tuning method: LoRA
- Checkpoint: checkpoints/controlled-expanded-180
- LoRA rank: 8
- LoRA alpha: 16
- Training epochs: 20
- Random seed: 42

No additional training or checkpoint modification was
performed for this evaluation.

## Dataset

File: data/independent_eval_v0.2.json

Total examples: 60

Each of the six classes contains 10 examples.

The tickets and labels were generated with AI assistance
for this project. They are synthetic, not collected from
a real helpdesk, and were not independently annotated.

Validation checks confirmed:

- Valid JSON structure
- Valid classification labels
- Non-empty ticket descriptions
- No exact duplicate evaluation texts
- No normalized exact-text overlap with the original
  or additional training datasets

Semantic independence and the absence of near-duplicates
were not established.

## Overall Results

| Metric | Value |
|---|---:|
| Accuracy | 0.9667 |
| Precision Macro | 0.9682 |
| Recall Macro | 0.9667 |
| F1 Macro | 0.9666 |
| Correct predictions | 58 |
| Incorrect predictions | 2 |
| Total examples | 60 |

## Per-Class Results

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PASSWORD_RESET | 0.9091 | 1.0000 | 0.9524 | 10 |
| ACCESS_ISSUE | 1.0000 | 1.0000 | 1.0000 | 10 |
| HARDWARE_FAILURE | 1.0000 | 1.0000 | 1.0000 | 10 |
| SOFTWARE_INSTALL | 0.9000 | 0.9000 | 0.9000 | 10 |
| NETWORK_LATENCY | 1.0000 | 1.0000 | 1.0000 | 10 |
| GENERAL_QUERY | 1.0000 | 0.9000 | 0.9474 | 10 |

## Confusion Matrix

Rows represent actual labels.
Columns represent predicted labels.

Class order:

0. PASSWORD_RESET
1. ACCESS_ISSUE
2. HARDWARE_FAILURE
3. SOFTWARE_INSTALL
4. NETWORK_LATENCY
5. GENERAL_QUERY

| Actual / Predicted | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 10 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 10 | 0 | 0 | 0 |
| 3 | 1 | 0 | 0 | 9 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 10 | 0 |
| 5 | 0 | 0 | 0 | 1 | 0 | 9 |

## Misclassified Tickets

### Ticket 36

Text:
"Please add the corporate password management application
to my new MacBook."

Actual: SOFTWARE_INSTALL

Predicted: PASSWORD_RESET

Possible explanation:
The classifier may associate password-related vocabulary
with password reset requests, even when the ticket asks
for an application installation.

### Ticket 55

Text:
"Could you explain the process for requesting approval
to purchase a new business laptop?"

Actual: GENERAL_QUERY

Predicted: SOFTWARE_INSTALL

Possible explanation:
The classifier may associate new computer requests with
software setup rather than administrative procedures.

These explanations are hypotheses, not direct evidence
of the model's internal decision process.

## Comparison With Previous Evaluation

| Metric | Controlled Test (14) | External Synthetic Set (60) |
|---|---:|---:|
| Accuracy | 0.9286 | 0.9667 |
| Precision Macro | 0.9444 | 0.9682 |
| Recall Macro | 0.9167 | 0.9667 |
| F1 Macro | 0.9111 | 0.9666 |

Both evaluations used the same frozen expanded checkpoint.

The datasets differ in composition and size; therefore,
these results must not be interpreted as a longitudinal
improvement in model performance.

## Limitations

- All 60 evaluation tickets are synthetic.
- The evaluation examples were created after previous
  model results had already been examined.
- No representative real-world helpdesk benchmark was used.
- Semantic overlap with training data has not been ruled out.
- Each category contains only 10 examples.
- The dataset does not establish production readiness.

## Conclusion

The frozen expanded BERT + LoRA classifier achieved
58 correct predictions out of 60 synthetic evaluation
examples, corresponding to 96.67% accuracy.

The model made two errors involving confusion between
request intent and related technical vocabulary.

The results provide additional exploratory evidence
of classification performance on new synthetic examples,
but generalization to real-world helpdesk tickets remains
unverified.
