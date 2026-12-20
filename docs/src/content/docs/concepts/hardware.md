---
title: Hardware requirements
description: What MapReader needs from your computer, step by step.
---

Mostly, yes. What needs serious hardware is training and running models on many patches.

| Step | Laptop (CPU) | Needs a GPU? |
|---|---|---|
| Download, load, patchify | ✓ | no |
| Annotate | ✓ | no |
| Train a classifier | slow, but fine for small experiments | recommended |
| Predict on a whole collection | slow for thousands of sheets | recommended |
| Text spotting | very slow | yes, in practice |

## Disk space

Maps and patches add up quickly. A map sheet can be tens of megabytes, and patchifying writes every patch as a separate image. Check free space before downloading or patchifying a large collection, and see [Organising your folders](../../using-mapreader/input-guidance/recommended-directory-structure/).

## Getting a GPU

MapReader uses a CUDA GPU automatically when one is available (`device="default"`), and the CPU otherwise. If your computer has no suitable GPU:

- **Google Colab** gives free, time-limited GPU access. Every [example notebook](../../examples/) has an *Open in Colab* button.
- **Your institution's computing service** may offer GPU machines or a JupyterHub.

## Text spotting

Text spotting relies on extra packages (Detectron2 and a model repository such as DeepSolo or MapTextPipeline) that are harder to install, especially on Windows and Apple silicon. See the [text spotting guide](../../using-mapreader/step-by-step-guide/6-spot-text/).
