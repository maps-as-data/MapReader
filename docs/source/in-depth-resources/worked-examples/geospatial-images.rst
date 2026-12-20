Geospatial images: Maps and earth observation imagery
=====================================================

MapReader was developed for maps and geospatial images.

..
    TODO: Add a note here that says that you should look through step-by-step guidance before engaging with the worked examples to understand the workflow.

Classification of one-inch OS maps
----------------------------------

.. image:: /_static/tutorial_classification_one_inch_maps_001.png
   :width: 400px
   :target: https://github.com/maps-as-data/mapreader-examples/tree/main/notebooks/geospatial/classification_one_inch_maps

We have provided two examples of how to use MapReader to identify railspace patches in one-inch OS maps.
Both examples demonstrate how to use MapReader with maps hosted on a tileserver.

Our examples show a full end-to-end use of the MapReader pipeline, including downloading, loading and patchifying map images, annotating patches to create training data, training a model and using the model to classify patches.

The ``classification_one_inch_maps`` example demonstrates how to use MapReader to classify patches using a standard patch-level classification model in which patches are used as inputs to the model.
It can be found `here <https://github.com/maps-as-data/mapreader-examples/blob/main/notebooks/geospatial/classification_one_inch_maps/Pipeline.ipynb>`__.

The ``context_classification_one_inch_maps`` example demonstrates how to use MapReader to classify patches using a context-level classification model in which patches and their surrounding patches (i.e. context) are used as inputs to the model.
It can be found `here <https://github.com/maps-as-data/mapreader-examples/tree/main/notebooks/geospatial/context_classification_one_inch_maps>`__.


Text spotting on one-inch OS maps
---------------------------------

We have provided examples of how to use MapReader to detect and recognize text on one-inch OS maps.
Like the classification examples, these use maps hosted on a tileserver.

Each example downloads, loads and patchifies map images, runs a pre-trained text spotting model on the patches, scales the predictions up to the whole map, converts them to geospatial coordinates and saves them as GeoJSON.
See the :doc:`Spot text </using-mapreader/step-by-step-guide/6-spot-text>` user guide for more information on each step.

There is one example for each text spotting framework:

- The ``dptext-detr`` example uses the ``DPTextDETRRunner``, which detects text but does not recognize it (i.e. it outputs bounding boxes and scores only).
  It can be found `here <https://github.com/maps-as-data/mapreader-examples/blob/main/notebooks/geospatial/text_spotting_one_inch_maps/dptext-detr/Pipeline.ipynb>`__.
- The ``deepsolo`` example uses the ``DeepSoloRunner``, which detects and recognizes text.
  It can be found `here <https://github.com/maps-as-data/mapreader-examples/blob/main/notebooks/geospatial/text_spotting_one_inch_maps/deepsolo/Pipeline.ipynb>`__.
- The ``wordspotter`` example uses the ``WordSpotterRunner``, which detects and recognizes text using `WordSpotter <https://github.com/maps-as-data/Self-Sequencer>`__ (part of the Self-Sequencer pipeline).
  It also shows how to search the recognized text.
  It can be found `here <https://github.com/maps-as-data/mapreader-examples/blob/main/notebooks/geospatial/text_spotting_one_inch_maps/wordspotter/Pipeline.ipynb>`__.

.. note:: The text spotting examples need the text spotting dependencies and model weights. See the `mapreader-examples README <https://github.com/maps-as-data/mapreader-examples#readme>`__ for how to install these.


Workshop notebooks
------------------

In the worked examples directory, we also have a number of notebooks that were used in our workshops.
These are **not** updated to align with the most recent version of MapReader, but instead they are dated and contain information about the MapReader version used at the time of the workshop.

If you want to run one of these you will need to install the version of MapReader that was used at the time of the workshop.
