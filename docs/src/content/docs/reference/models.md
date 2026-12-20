---
title: Models
description: Pre-trained models you can use with MapReader, what they were trained on, and their licences.
---

You can use these models to predict without training your own, or as a starting point for [fine-tuning](../../using-mapreader/step-by-step-guide/4-classify/train/). Classification models load with `timm`:

```python
import timm

model = timm.create_model(
    "hf_hub:Livingwithmachines/mr_resnest101e_finetuned_OS_6inch_2nd_ed_railspace_and_building",
    pretrained=True,
)
```

and can then be passed to `ClassifierContainer` (see [Predict](../../using-mapreader/step-by-step-guide/4-classify/infer/)).

:::caution[Licences to check]
Model licences on Hugging Face do not always match the data they were trained on. The 2022 training data is CC BY 4.0 on Zenodo but CC BY-NC-SA 4.0 on its Hugging Face copy, and the 2022 models are variously Apache-2.0, MIT and CC BY-NC 4.0. The MapReader team should confirm the intended licences, and whether models should inherit the terms of the source map scans (National Library of Scotland).
:::

## Patch classification: railspace and buildings

Trained on patches from Ordnance Survey six-inch to the mile maps, 2nd edition, scanned by the [National Library of Scotland](https://maps.nls.uk/os/).

| Model | Labels | Training data | Licence |
|---|---|---|---|
| [`mr_resnest101e_finetuned_OS_6inch_2nd_ed_railspace_and_building`](https://huggingface.co/Livingwithmachines/mr_resnest101e_finetuned_OS_6inch_2nd_ed_railspace_and_building) | no, railspace, building, railspace & building | [2022 gold standard](../data/#mapreader-data-sigspatial-2022) | Apache-2.0 |
| [`mr_resnest101e_finetuned_OS_6inch_2nd_ed_railspace`](https://huggingface.co/Livingwithmachines/mr_resnest101e_finetuned_OS_6inch_2nd_ed_railspace) | no, railspace | [2024 annotations](../data/#railspace-and-building-annotations-2024) | Apache-2.0 |
| [`mr_resnest101e_finetuned_OS_6inch_2nd_ed_building`](https://huggingface.co/Livingwithmachines/mr_resnest101e_finetuned_OS_6inch_2nd_ed_building) | no, building | [2024 annotations](../data/#railspace-and-building-annotations-2024) | Apache-2.0 |

All three are ResNeSt-101e networks. Their model cards do not yet report evaluation metrics; the
[SIGSPATIAL 2022 paper](https://doi.org/10.1145/3557919.3565812) reports results for the original experiments.

### Research models from the 2022 paper

Eight architectures fine-tuned for the experiments in the [SIGSPATIAL 2022 paper](https://doi.org/10.1145/3557919.3565812), all with the four railspace/building labels. One of them, `mr_resnest101e_timm_pretrain_railspace_and_building`, labelled about 30 million patches on nearly 16,000 map sheets; the results can be explored in the [NLS MapReader viewer](https://maps.nls.uk/projects/mapreader/).
[See all eight on Hugging Face](https://huggingface.co/models?other=arxiv:2111.15592).

## Text spotting

Text spotting models are not hosted by MapReader. Download a config file and weights from the model's own repository (see [Spot text](../../using-mapreader/step-by-step-guide/6-spot-text/)):

| Runner | Model repository | Notes |
|---|---|---|
| `MapTextRunner` | [MapTextPipeline](https://github.com/maps-as-data/MapTextPipeline) | recommended: `ViTAEv2_S/rumsey/final_rumsey.yaml` with `rumsey-finetune.pth`, fine-tuned on historical maps |
| `DeepSoloRunner` | [DeepSolo](https://github.com/maps-as-data/DeepSolo) | general scene-text models |
| `DPTextDETRRunner` | [DPText-DETR](https://github.com/maps-as-data/DPText-DETR) | detection only (no recognition) |
| `WordSpotterRunner` | [Self-Sequencer](https://github.com/maps-as-data/Self-Sequencer) | config `config_96voc.yaml` with `model.pth` |

## Share a model

Trained a model others could use? Put it on Hugging Face with a model card that lists the map collection, labels, annotation counts, metrics and licence, and [tell us about it](../../community-and-contributions/share-your-story/).
