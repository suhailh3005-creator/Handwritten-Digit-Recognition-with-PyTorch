# Handwritten Digit Recognition with PyTorch

A reproducible MNIST classification experiment comparing a baseline multilayer perceptron (MLP) with a deeper MLP that uses batch normalization and dropout. The project uses native PyTorch for model definition, training, checkpointing, and inference, and evaluates the selected checkpoints once on the official MNIST test set.

## Completed experiment

The best checkpoint for each model was selected by validation loss. Both selected checkpoints were evaluated on the same 10,000 official MNIST test examples. The official test set was not used for training, model selection, or tuning.

| Metric | Baseline MLP | Improved MLP |
|---|---:|---:|
| Trainable parameters | 101,770 | 235,914 |
| Best validation loss | 0.0852 (epoch 7) | 0.0666 (epoch 12) |
| Best validation accuracy | 97.6833% (epoch 14) | 98.3833% (epoch 12) |
| Test loss | 0.0809 | **0.0573** |
| Test accuracy | 97.6000% | **98.3900%** |
| Macro precision | 97.6227% | **98.3842%** |
| Macro recall | 97.5671% | **98.3754%** |
| Macro F1-score | 97.5868% | **98.3787%** |

The improved MLP made 161 test errors; the baseline made 240. This is a 0.79 percentage-point accuracy difference on this test set. The detailed results and per-class reports are in [results/report.md](results/report.md) and [results/final_test_evaluation.json](results/final_test_evaluation.json).

The saved checkpoints, histories, comparison, test metrics, and figures have a SHA-256 integrity listing at [results/SHA256SUMS](results/SHA256SUMS). The training artifacts were preserved while preparing this documentation.

## Architectures

Both models receive standardized grayscale images shaped `[batch, 1, 28, 28]`, flatten each image to 784 values, and return ten raw logits. `CrossEntropyLoss` consumes those logits directly.

| Model | Layers | Trainable parameter count |
|---|---|---:|
| Baseline MLP | Flatten → Linear(784, 128) → ReLU → Linear(128, 10) | 101,770 |
| Improved MLP | Flatten → Linear(784, 256) → BatchNorm1d → ReLU → Dropout(0.3) → Linear(256, 128) → BatchNorm1d → ReLU → Dropout(0.3) → Linear(128, 10) | 235,914 |

The baseline has 100,480 parameters in its first linear layer and 1,290 in its output layer. The improved model has 200,960 in its first linear layer, 512 in its first batch-normalization layer, 32,896 in its second linear layer, 256 in its second batch-normalization layer, and 1,290 in its output layer.

## Learning curves

![Training and validation loss by epoch](results/mlp_loss_curves.png)

![Training and validation accuracy by epoch](results/mlp_accuracy_curves.png)

## Test-set confusion matrices and examples

Rows in each confusion matrix are true labels; columns are predicted labels. The diagonal contains correct predictions.

![Baseline MLP confusion matrix](results/baseline_mlp_confusion_matrix.png)

![Improved MLP confusion matrix](results/improved_mlp_confusion_matrix.png)

The example plots show five correct predictions and five errors per model, with true and predicted digits labeled. Displayed images have the MNIST normalization reversed.

- [Baseline prediction examples](results/baseline_mlp_predictions.png)
- [Improved prediction examples](results/improved_mlp_predictions.png)

## Per-class classification report

Precision, recall, and F1 are shown for each digit. Support is the number of test images for that digit. The full scikit-learn text and dictionary reports, weighted averages, and confusion matrices are stored in the final JSON and detailed report.

| Digit | Support | Baseline P | Baseline R | Baseline F1 | Improved P | Improved R | Improved F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 980 | 98.97% | 97.96% | 98.46% | 98.68% | 99.29% | 98.98% |
| 1 | 1,135 | 99.47% | 98.77% | 99.12% | 98.95% | 99.47% | 99.21% |
| 2 | 1,032 | 97.68% | 98.06% | 97.87% | 98.08% | 98.84% | 98.46% |
| 3 | 1,010 | 97.24% | 97.62% | 97.43% | 98.60% | 97.72% | 98.16% |
| 4 | 982 | 98.85% | 96.13% | 97.47% | 98.37% | 98.07% | 98.22% |
| 5 | 892 | 98.29% | 96.64% | 97.46% | 98.10% | 98.32% | 98.21% |
| 6 | 958 | 98.42% | 97.60% | 98.01% | 98.44% | 98.75% | 98.59% |
| 7 | 1,028 | 94.41% | 98.64% | 96.48% | 98.06% | 98.15% | 98.10% |
| 8 | 974 | 96.63% | 97.23% | 96.93% | 98.85% | 97.43% | 98.14% |
| 9 | 1,009 | 96.26% | 97.03% | 96.64% | 97.72% | 97.72% | 97.72% |
| **Macro average** | **10,000** | **97.62%** | **97.57%** | **97.59%** | **98.38%** | **98.38%** | **98.38%** |

## Interpretation

The improved model has more capacity from its extra hidden layer and wider first hidden layer. Batch normalization can make intermediate activations easier to optimize, while dropout regularizes training by randomly omitting hidden activations. These changes are consistent with the improved model's lower validation and test loss and higher test metrics. The experiment changed depth, width, batch normalization, and dropout together, so it cannot attribute the gain to any one component.

The baseline's largest individual test confusions were true 9 predicted as 7 and true 4 predicted as 9 (15 examples each). For the improved MLP, the largest was true 4 predicted as 9 (9 examples). The baseline's lowest class recall was digit 4 at 96.13%; the improved model's lowest was digit 8 at 97.43%.

## Setup

The project was run with Python 3.14.9, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.5, scikit-learn 1.9.1, and Matplotlib 3.11.2 on CUDA (Quadro T1000). `requirements.txt` lists the required packages without version pins; installs on different Python, CUDA, or hardware configurations may vary.

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

## Execution

### Use the preserved completed run

The trained checkpoints and histories are already in `results/`. To regenerate the final test metrics and plots from those checkpoints:

```bash
.venv/bin/python phase4_final_evaluation.py
```

This evaluates the existing checkpoints; it does not train them. It rewrites the final test JSON and test visualizations.

### Reproduce the experiment

MNIST downloads into `data/` on first use. For a fresh reproduction, run the phases in order:

```bash
.venv/bin/python phase1_data_exploration.py
.venv/bin/python baseline_mlp.py
.venv/bin/python improved_mlp.py
.venv/bin/python compare_mlps.py
.venv/bin/python phase4_final_evaluation.py
```

**Training scripts write to the same checkpoint and history paths as the completed run.** To preserve this submission's checkpoints and results unchanged, reproduce in a separate copy of the project. The Phase 1 script opens a sample-image window.

## Reproducibility

- Python, NumPy, and PyTorch random generators are seeded with `42`; CUDA is seeded when available.
- Training and validation use a stratified 54,000/6,000 split of the official 60,000-image training set.
- Both MLPs use batch size 128, Adam, learning rate 0.001, and a 15-epoch budget.
- Inputs are converted to `[0, 1]` then standardized with mean `0.1307` and standard deviation `0.3081`.
- The best checkpoint is selected using validation loss. The official 10,000-image test set is used only for final evaluation.
- Deterministic algorithms are requested where practical. Exact results can still vary with hardware, CUDA/PyTorch builds, or nondeterministic operations.

## Limitations and future improvements

- This is one training run per architecture with one seed; repeat runs would better quantify variability.
- Depth, width, batch normalization, and dropout changed together in the improved model, so their individual effects are not isolated.
- MNIST is a small, clean benchmark and does not represent the full variation of real handwriting or scanned documents.
- The comparison does not include confidence calibration, statistical significance testing, or a CNN.
- Future work could run multiple seeds, perform controlled ablations, inspect model confidence and error examples, and compare a CNN while keeping the test set reserved for final evaluation.

## Project files

| File | Purpose |
|---|---|
| `phase1_data_exploration.py` | MNIST wrapper, split/loaders, and data exploration |
| `models.py` | Baseline and improved MLP definitions |
| `baseline_mlp.py` | Baseline training and shared training helpers |
| `improved_mlp.py` | Improved MLP training |
| `compare_mlps.py` | Validation history comparison and curves |
| `phase4_final_evaluation.py` | Test-only evaluation and visualizations |
| `results/report.md` | Detailed numerical results and confusion matrices |
| `results/SHA256SUMS` | Integrity hashes for the completed experiment artifacts |
| `results/` | Preserved checkpoints, histories, metrics, and figures |
