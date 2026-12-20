---
title: Using MapReader responsibly
description: What machine-made labels can and cannot tell you, and how to report them.
---

:::caution[Draft]
This page is a first draft. It needs review by the MapReader team before publication.
:::

MapReader turns map images into data at a scale no person could annotate. That data is made by a model trained on someone's choices, from maps made by someone else. Each layer shapes what the results can support.

## The maps are not neutral

Historical maps record what their makers chose to survey and how they chose to draw it. The Ordnance Survey maps MapReader was built on show Britain as a state mapping agency saw it; the sheets in its first dataset were printed between 1888 and 1913. Features that agency did not map, mapped inconsistently, or drew differently across sheets and editions will be missing or uneven in your results too, and a model cannot recover them.

## Labels encode decisions

A label such as `railspace` is a definition someone wrote, applied by annotators who judged borderline patches. Write your label definitions down, annotate with more than one person where you can, and publish both with your results.

## Every dataset contains errors

Predictions are inferred, so some will be wrong, and errors are rarely random: they cluster on faint printing, dense towns, sheet edges or unusual map styles. Before drawing conclusions:

- [evaluate](../evaluating-models/) on held-back patches that include the hard cases;
- look at examples of errors, not only scores;
- consider how errors could bias the pattern you are measuring (for example, if a feature is missed more often in towns).

## Say how the data was made

When you share MapReader outputs, record:

- the map collection, sheets, editions and their licence;
- the MapReader version, model and confidence threshold;
- label definitions, how many patches were annotated and by whom;
- evaluation results, including per-label scores.

## Respect the source collections

Map scans come with licences and terms from the libraries that hold them. Models and datasets made from them may inherit those terms: check before redistributing patches, annotations or models.
