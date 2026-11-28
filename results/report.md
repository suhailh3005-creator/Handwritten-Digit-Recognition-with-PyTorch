# MNIST MLP Experiment: Final Results

## Protocol

The baseline and improved MLP checkpoints were selected by minimum validation loss and evaluated on the same official 10,000-image MNIST test split. No test data was used for training, hyperparameter selection, checkpoint selection, or model modification. Test loss is aggregated as each batch's mean cross-entropy multiplied by its sample count, divided by 10,000. Labels are ordered 0 through 9. The evaluation ran on CUDA with batch size 128.

| Model | Checkpoint | Selected epoch | Validation loss at checkpoint | Parameters |
|---|---|---:|---:|---:|
| Baseline MLP | `results/baseline_mlp_best.pt` | 7 | 0.0852 | 101,770 |
| Improved MLP | `results/improved_mlp_best.pt` | 12 | 0.0666 | 235,914 |

## Validation and test comparison

Validation accuracy below is the best observed validation accuracy from the training history. For the baseline, its highest validation accuracy (epoch 14) differs from the best-validation-loss checkpoint (epoch 7); final test evaluation uses the epoch 7 checkpoint as planned.

| Metric | Baseline MLP | Improved MLP |
|---|---:|---:|
| Best validation loss | 0.0852 | 0.0666 |
| Best validation accuracy | 97.6833% | 98.3833% |
| Test loss | 0.0809 | **0.0573** |
| Test accuracy | 97.6000% | **98.3900%** |
| Macro precision | 97.6227% | **98.3842%** |
| Macro recall | 97.5671% | **98.3754%** |
| Macro F1-score | 97.5868% | **98.3787%** |
| Test errors | 240 | **161** |

The improved MLP leads on all listed test metrics. Its test accuracy is 0.79 percentage points higher and it makes 79 fewer mistakes on the 10,000 test images. This describes this run and split; it is not a multi-seed significance estimate.

## Learning curves

![Loss curves](mlp_loss_curves.png)

![Accuracy curves](mlp_accuracy_curves.png)

## Confusion matrices

Rows are true digits and columns are predicted digits. The accompanying images show the matrices with counts and color shading.

### Baseline MLP

![Baseline confusion matrix](baseline_mlp_confusion_matrix.png)

| True / Pred. | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 960 | 0 | 2 | 0 | 0 | 2 | 4 | 4 | 3 | 5 |
| 1 | 0 | 1121 | 4 | 1 | 0 | 0 | 2 | 4 | 3 | 0 |
| 2 | 1 | 0 | 1012 | 2 | 1 | 0 | 1 | 9 | 6 | 0 |
| 3 | 0 | 0 | 1 | 986 | 0 | 4 | 0 | 9 | 5 | 5 |
| 4 | 0 | 0 | 5 | 0 | 944 | 1 | 3 | 12 | 2 | 15 |
| 5 | 2 | 0 | 0 | 11 | 1 | 862 | 2 | 1 | 8 | 5 |
| 6 | 4 | 3 | 4 | 1 | 2 | 4 | 935 | 3 | 2 | 0 |
| 7 | 0 | 0 | 5 | 2 | 0 | 0 | 0 | 1014 | 2 | 5 |
| 8 | 3 | 1 | 3 | 6 | 3 | 3 | 2 | 3 | 947 | 3 |
| 9 | 0 | 2 | 0 | 5 | 4 | 1 | 1 | 15 | 2 | 979 |

### Improved MLP

![Improved confusion matrix](improved_mlp_confusion_matrix.png)

| True / Pred. | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 973 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0 |
| 1 | 0 | 1129 | 3 | 0 | 0 | 1 | 2 | 0 | 0 | 0 |
| 2 | 0 | 1 | 1020 | 2 | 1 | 0 | 1 | 4 | 2 | 1 |
| 3 | 0 | 0 | 3 | 987 | 0 | 5 | 0 | 6 | 4 | 5 |
| 4 | 0 | 0 | 2 | 1 | 963 | 0 | 6 | 1 | 0 | 9 |
| 5 | 2 | 0 | 0 | 4 | 1 | 877 | 4 | 1 | 2 | 1 |
| 6 | 3 | 2 | 0 | 0 | 4 | 3 | 946 | 0 | 0 | 0 |
| 7 | 1 | 5 | 8 | 1 | 0 | 0 | 0 | 1009 | 1 | 3 |
| 8 | 5 | 1 | 3 | 0 | 3 | 4 | 1 | 4 | 949 | 4 |
| 9 | 2 | 2 | 0 | 6 | 6 | 3 | 0 | 3 | 1 | 986 |

## Classification reports

Precision, recall, F1, and support for every class are shown below. Macro and weighted averages are included after the per-class rows.

### Baseline MLP

| Digit | Precision | Recall | F1-score | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.9897 | 0.9796 | 0.9846 | 980 |
| 1 | 0.9947 | 0.9877 | 0.9912 | 1,135 |
| 2 | 0.9768 | 0.9806 | 0.9787 | 1,032 |
| 3 | 0.9724 | 0.9762 | 0.9743 | 1,010 |
| 4 | 0.9885 | 0.9613 | 0.9747 | 982 |
| 5 | 0.9829 | 0.9664 | 0.9746 | 892 |
| 6 | 0.9842 | 0.9760 | 0.9801 | 958 |
| 7 | 0.9441 | 0.9864 | 0.9648 | 1,028 |
| 8 | 0.9663 | 0.9723 | 0.9693 | 974 |
| 9 | 0.9626 | 0.9703 | 0.9664 | 1,009 |
| Macro average | 0.9762 | 0.9757 | 0.9759 | 10,000 |
| Weighted average | 0.9762 | 0.9760 | 0.9760 | 10,000 |

### Improved MLP

| Digit | Precision | Recall | F1-score | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.9868 | 0.9929 | 0.9898 | 980 |
| 1 | 0.9895 | 0.9947 | 0.9921 | 1,135 |
| 2 | 0.9808 | 0.9884 | 0.9846 | 1,032 |
| 3 | 0.9860 | 0.9772 | 0.9816 | 1,010 |
| 4 | 0.9837 | 0.9807 | 0.9822 | 982 |
| 5 | 0.9810 | 0.9832 | 0.9821 | 892 |
| 6 | 0.9844 | 0.9875 | 0.9859 | 958 |
| 7 | 0.9806 | 0.9815 | 0.9810 | 1,028 |
| 8 | 0.9885 | 0.9743 | 0.9814 | 974 |
| 9 | 0.9772 | 0.9772 | 0.9772 | 1,009 |
| Macro average | 0.9838 | 0.9838 | 0.9838 | 10,000 |
| Weighted average | 0.9839 | 0.9839 | 0.9839 | 10,000 |

The baseline's largest single confusion was true 9 predicted as 7 (15 samples), tied with true 4 predicted as 9 (15). The improved model's largest was true 4 predicted as 9 (9). The baseline has its lowest recall on digit 4 (96.13%); the improved model's lowest recall is on digit 8 (97.43%).

## Correct and incorrect examples

![Baseline examples](baseline_mlp_predictions.png)

![Improved examples](improved_mlp_predictions.png)

## Why the improved model performed better

The improved network is both wider and deeper, giving it more representational capacity. Batch normalization normalizes hidden activations during training, and dropout regularizes the hidden representations. The improved run also showed a much smaller train-validation accuracy gap at its best-loss checkpoint in the validation comparison. These results support the combined architecture's stronger performance in this experiment, but do not establish which component caused the improvement because multiple architectural changes were made together.

## Reproducibility and limitations

The experiment used seed 42, a stratified 54,000/6,000 train-validation split, batch size 128, Adam at learning rate 0.001, and 15 epochs. Images were scaled to `[0, 1]` and standardized with MNIST mean 0.1307 and standard deviation 0.3081. The software environment used Python 3.14.9, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.5, scikit-learn 1.9.1, and Matplotlib 3.11.2 on a CUDA Quadro T1000. Exact repeatability can vary across hardware and software builds.

This is one run per model and one dataset split; it does not estimate variation across seeds or test statistical significance. MNIST is a clean, limited benchmark. The deeper architecture, width, batch normalization, and dropout changed together, preventing component-level conclusions. Further work could include repeated seeds, controlled ablations, calibration analysis, and a CNN, with the test set still reserved for final evaluation.
