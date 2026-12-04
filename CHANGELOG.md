
# Changelog

All notable changes to this project will be documented in this file.

The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]


## [Unreleased]

## [0.2.0] - 2026-12-04

### Added
- Expanded the synthetic helpdesk dataset from 90 to 180 tickets.
- Added 90 labeled training examples across six categories.
- Introduced documented labeling guidelines.
- Added reproducible dataset splitting and data leakage tests.
- Added detailed evaluation reports and confusion matrices.
- Added a separate synthetic evaluation dataset with 60 tickets.
- Added validation for external evaluation datasets.
- Expanded the automated test suite to 21 tests.

### Changed
- Additional examples are restricted to the training split.
- Validation and test splits remain fixed across controlled experiments.
- Updated Gradio to use the expanded LoRA checkpoint.
- Reused the loaded model between predictions.
- Improved dark-theme readability and routing information.
- Updated the CLI default checkpoint.
- Updated the application for Gradio 6 compatibility.
- Clarified that classification scores are not calibrated confidence estimates.

### Fixed
- Prevented silent rule-based fallback when model inference fails.
- Improved detection of duplicate examples and exact dataset overlap.
- Improved separation between trained predictions and demonstration mode.

### Evaluation Results

Controlled experiments using the same 14 test examples:

| Metric | Original Dataset | Expanded Dataset |
|---|---:|---:|
| Accuracy | 57.14% | 92.86% |
| Macro F1 | 58.97% | 91.11% |

Additional evaluation using 60 synthetic tickets:

| Metric | Expanded Model |
|---|---:|
| Accuracy | 96.67% |
| Macro Precision | 96.82% |
| Macro Recall | 96.67% |
| Macro F1 | 96.66% |

### Known Limitations
- Training and evaluation examples are synthetic.
- The controlled test set contains only 14 examples.
- Evaluation data was created after previous development results were examined.
- Semantic overlap has not been fully ruled out.
- Real-world helpdesk performance remains unverified.
- Classification scores are not calibrated probabilities.
- Routing actions and SLAs are illustrative simulations.
- Trained adapter weights are not stored in Git; the release ZIP will be distributed as a GitHub Release asset.
- The project remains an experimental prototype.

## [0.1.0] - 2026-11-23

### Added
- BERT-based IT helpdesk ticket classification.
- LoRA fine-tuning using Hugging Face PEFT.
- Six helpdesk ticket categories.
- Gradio interface for ticket classification.
- Stratified training, validation, and test splits.
- Accuracy, macro precision, recall, and F1-score metrics.
- Automated tests for the LoRA implementation.

### Changed
- Improved prediction source transparency in the Gradio interface.
- Improved reproducibility with a fixed random seed.
- Selected the best checkpoint using validation F1-score.

### Known Limitations
- Dataset contains only 90 labeled examples.
- Model performance has not been validated on a larger independent dataset.
- Training results may vary across hardware and environments.
- The current base model is English BERT, not Portuguese BERTimbau.
