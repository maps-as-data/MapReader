---
title: Evaluating a model
description: What the metrics MapReader reports mean, and which ones to look at.
---

When you [train a classifier](../../using-mapreader/step-by-step-guide/4-classify/train/), MapReader records metrics for each phase (`train`, `val`, and `test` if you calculate them). List them with `my_classifier.list_metrics()` and plot them with `plot_metric`.

## Loss

**Loss** measures how far the model's predictions are from your labels; lower is better. MapReader keeps the model with the lowest *validation* loss.

Watch training and validation loss together. If training loss keeps falling while validation loss rises, the model is memorising your annotations rather than learning the feature (overfitting): you need more or more varied annotations, or fewer epochs.

## Precision, recall and F-score

For a label such as `railspace`:

- **Precision**: of the patches the model called railspace, how many really are. Low precision means false alarms.
- **Recall**: of the patches that really are railspace, how many the model found. Low recall means misses.
- **F-score**: a single number balancing the two.

Which matters more depends on your question. Counting all the stations in a county needs high recall; a sample of clear examples for close reading needs high precision.

## Averages: per label, micro, macro, weighted

MapReader calculates each metric per label (e.g. `fscore_1`) and averaged across labels:

| Suffix | How labels are combined | Read it as |
|---|---|---|
| `_micro` | pool every patch, then calculate | overall accuracy; dominated by the commonest label |
| `_macro` | calculate per label, then take the mean | every label counts equally, however rare |
| `_weighted` | per-label mean, weighted by how many patches have each label | between the two |

Map features are usually rare: most patches are "no". A model that answers "no" to everything can score a high micro average while being useless. **Look at the per-label scores, and the macro average, for the labels you care about.**

## ROC AUC

`rocauc_*` measures how well the model's confidence scores separate one label from the rest, across every possible threshold (1.0 is perfect; 0.5 is guessing). It is useful when you will choose your own confidence threshold, as in the [explore predictions](../../tutorials/explore-predictions/) example.

## Beyond the numbers

Metrics are only as good as the test set. Hold back annotated patches the model never trains on, make sure they include the hard cases (faint lines, dense towns, map edges), and look at examples of errors with `show_inference_sample_results` before trusting a score.
