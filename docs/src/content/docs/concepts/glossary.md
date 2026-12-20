---
title: Glossary
description: Terms used throughout the MapReader documentation.
---

**Annotation**
: A label given to a patch by a person, used to train and test a model. See [Annotate](../../using-mapreader/step-by-step-guide/3-annotate/).

**Classifier**
: A model that assigns one label to each patch. In MapReader, `ClassifierContainer` holds the model, data and training settings.

**Confidence**
: The model's score (0–1) for its predicted label. Choosing a confidence threshold trades missed features against false alarms.

**Fine-tuning**
: Training a model that was already trained on general images (e.g. from Hugging Face) further on your own annotations.

**Georeferenced**
: An image whose pixels have known coordinates on the Earth. Georeferenced maps produce outputs that can go on a map.

**IIIF**
: The International Image Interoperability Framework: a standard many libraries use to serve images, including maps. MapReader can [download from IIIF servers](../../using-mapreader/step-by-step-guide/1-download/#downloading-maps-from-iiif-servers).

**Inference (prediction)**
: Using a trained model to label patches nobody has annotated.

**Labels map**
: The dictionary linking label numbers to names, e.g. `{0: "no", 1: "railspace"}`.

**Metadata**
: Information about each map (sheet ID, date, coordinates), loaded from a CSV, Excel or GeoJSON file. See [Preparing metadata](../../using-mapreader/input-guidance/preparing-metadata/).

**Parent**
: A whole map image, before it is sliced into patches. `MapImages` keeps track of parents and their patches.

**Patch**
: A small square cut from a parent image, the unit MapReader labels.

**Patchify**
: To slice parent images into patches. See [Choosing a patch size](../patch-size/).

**Text spotting**
: Detecting where text is on a map and reading what it says. See [Spot text](../../using-mapreader/step-by-step-guide/6-spot-text/).

**Tile server (XYZ)**
: A web service that serves a map as small square tiles at each zoom level. MapReader can [download maps from tile servers](../../using-mapreader/input-guidance/accessing-maps-via-tileservers/).
