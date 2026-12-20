---
title: Choosing a patch size
description: How big your patches should be, and whether to measure them in pixels or meters.
---

Every MapReader task starts by slicing maps into patches, so patch size shapes everything after it:
what a label can mean, how many patches you annotate, and how long training and prediction take.

## Match the patch to the feature

A patch is the unit of meaning: the model answers "does this square contain the feature?" for each one.

- **Too small**, and a patch shows only a fragment (a few lines of a railway, half a building), so even a person could not label it with confidence.
- **Too large**, and a patch mixes many things, so a "yes" tells you little about *where* the feature is.

A good rule: pick the smallest size at which you can still label a patch confidently by eye. Annotate a few dozen patches at two or three sizes before committing.

## Pixels or meters

```python
my_files.patchify_all(patch_size=100)                   # 100 × 100 pixels (the default)
my_files.patchify_all(method="meters", patch_size=50)   # 50 × 50 meters on the ground
```

- **Pixels** work for any image, georeferenced or not.
- **Meters** need coordinates in your metadata (see [Load](../../using-mapreader/step-by-step-guide/2-load/)). Use them when your maps come from series at different scales or scan resolutions and you want every patch to cover the same area of ground.

## Overlap

`overlap` repeats a margin of each patch in its neighbours. It mostly helps [text spotting](../../using-mapreader/step-by-step-guide/6-spot-text/), where a word cut at a patch edge would otherwise be missed:

```python
my_files.patchify_all(patch_size=1024, overlap=0.1)  # 10% overlap
```

Overlap multiplies the number of patches, and with it the time and storage every later step needs.

## The cost of a choice

Halving the patch size quadruples the number of patches. That means more to annotate for the same coverage, and four times as many predictions. Patch size also cannot be changed later without re-patchifying, re-annotating and retraining, so it is worth the early experiment.
