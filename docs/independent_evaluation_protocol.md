
# Independent Evaluation Protocol — v0.2

## Objective

Evaluate the generalization of the BERT + LoRA helpdesk
classifier using previously unseen helpdesk tickets.

## Frozen Model

Checkpoint:
checkpoints/controlled-expanded-180

The model weights and training configuration must remain
unchanged throughout this evaluation.

## Evaluation Dataset

File:
data/independent_eval_v0.2.json

Target size: 60 tickets.

Each of the six categories should contain 10 tickets.

## Data Requirements

1. Tickets must not appear in the original 90 examples.
2. Tickets must not appear in the 90 additional examples.
3. Tickets must not contain exact duplicates.
4. Tickets should represent realistic helpdesk requests.
5. Each ticket must have one manually reviewed label.
6. Semantic near-duplicates should be reviewed manually.
7. Personal or confidential information must be removed.

## Data Provenance

Document whether examples come from anonymized real requests,
publicly available sources, or newly generated synthetic data.

Synthetic examples must be identified as synthetic.
They must not be presented as evidence of real-world performance.

## Evaluation Rules

- Do not retrain the model using evaluation examples.
- Do not modify the checkpoint based on evaluation results.
- Do not select hyperparameters using this dataset.
- Report all six categories, including weak results.
- Report accuracy, precision, recall and macro F1.
- Include the confusion matrix and misclassified tickets.

## Limitations

The existing controlled test set contains only 14 examples
and has been consulted during development.

A new evaluation set can provide additional evidence of
generalization, but a synthetic evaluation dataset cannot
replace testing with representative real-world requests.
