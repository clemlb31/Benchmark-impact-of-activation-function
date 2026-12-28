# ReLU vs GELU: does the activation function matter?

96 training runs on four tasks, compared in pairs: each GELU run has a ReLU twin with the same data split, seed, batch size and batch-norm setting. PyTorch.

**Short answer:** not much, except in one regime. With large batches and no batch norm, the beverage-price network trained with GELU ended with a test error 13 to 102 times higher than its ReLU twin.

![Test loss ratio for each pair](plots/paired_comparison.png)

*Each dot is one pair. The diamond is the geometric mean with a 95% bootstrap interval. Left of 1, GELU is better.*

## Results

Test loss, GELU divided by ReLU, 12 pairs per task:

| Task | Model | Ratio | 95% interval | GELU better | p (Wilcoxon) |
|---|---|---|---|---|---|
| Beverage order price | MLP | 2.10 | 0.88 to 5.74 | 5 / 12 | 0.38 |
| Exam scores | MLP | 0.986 | 0.975 to 0.995 | 9 / 12 | 0.016 |
| MNIST | CNN | 0.957 | 0.859 to 1.058 | 5 / 12 | 0.73 |
| Food price inflation | LSTM | 1.023 | 0.982 to 1.053 | 1 / 12 | 0.034 |

- **No average winner.** The two small p-values point in opposite directions, and neither survives a correction for four tests (threshold 0.0125).
- **The average hides an interaction.** On the beverage task, at batch size 2048 without batch norm, test MSE is 30 to 37 with ReLU and 380 to 3,219 with GELU, for all three seeds. At batch size 64 without batch norm, GELU is the better one for all three seeds. With batch norm the gap disappears.
- **GELU does not overfit more.** The rise of the validation loss after its best epoch is not distinguishable between the two on any task once the number of tests is taken into account.
- **MNIST accuracy** is 99.42% for ReLU and 99.47% for GELU.

## Limits

- Three seeds per configuration. The 12 pairs of a task share three data splits, so the intervals are optimistic.
- The LSTM does not learn the inflation task: in most runs the validation loss is lowest in the first few epochs. That row compares two models that both fail.
- The beverage price is a known formula (units × price × (1 − discount)), so that task measures function approximation, not prediction.
- Models are evaluated at the last epoch, not at the best validation epoch.
- A fifth task (Animals-10 images) was implemented but not run for lack of compute.

## Setup

| Task | Architecture | Batch sizes | Epochs |
|---|---|---|---|
| [Beverage order price](https://www.kaggle.com/datasets/sebastianwillmann/beverage-sales) | dense 64, 32 | 64, 2048 | 100 |
| [Exam scores](https://www.kaggle.com/datasets/minahilfatima12328/performance-trends-in-education/data) | dense 128, 64, 32 | 32, 1024 | 100 |
| [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) | 4 conv layers, dense 256, 128 | 64, 1024 | 40 |
| [Food price inflation](https://www.kaggle.com/datasets/umitka/food-price-inflation/data) | 2-layer LSTM (64), dense head | 32, 1024 | 100 |

All runs use Adam with a learning rate of 0.001, seeds 1 to 3, with and without batch norm.

## Reproduce

```bash
pip install -r requirements.txt
python compare.py        # table and figure above, from the saved histories
pytest
```

The training histories are in `results/`. To train again, run `model_training.ipynb` (needs the Kaggle CLI for the data).

| Path | Content |
|---|---|
| `compare.py` | paired analysis |
| `model_training.ipynb` | training grid |
| `results_visualization.ipynb` | loss curves and box plots, saved in `plots/` |
| `brevage_sales.py`, `student_performance.py`, `mnist.py`, `food_price.py`, `animal10.py` | preprocessing and model for each task |

Course project, December 2025, with [remi2507](https://github.com/remi2507).
