Output types
============

MapReader can save its outputs in three main formats:

- :ref:`CSV <output_csv>` files, for tabular data such as your patch and parent metadata and your patch classification predictions.
- :ref:`GeoJSON <output_geojson>` files, for georeferenced patches and text spotting predictions that you'd like to load into GIS software.
- :ref:`Web Annotations <output_web_annotations>`, for predictions saved in the W3C `Web Annotation Data Model <https://www.w3.org/TR/annotation-model/>`__ format and linked to the source image (currently for maps downloaded from IIIF).

This page explains which methods produce each format and what the files look like.

.. note:: The examples below are shortened to show the structure of each file. Your files will contain more rows/features and may contain more columns, depending on the metadata you have added.

.. _output_csv:

CSV
---

CSV files are MapReader's default output format.
They are produced whenever a dataframe is saved, for example:

- ``MapImages.convert_images(save=True)`` saves your parent and patch metadata as ``parent_df.csv`` and ``patch_df.csv`` (see the :doc:`Load </using-mapreader/step-by-step-guide/2-load>` guide).
- ``ClassifierContainer.save_predictions(set_name)`` saves your patch dataframe, with inference columns added, as ``{set_name}_predictions_patch_df.csv`` (see the :doc:`Infer </using-mapreader/step-by-step-guide/4-classify/infer>` guide).
- ``to_csv`` on a text spotting runner saves your patch, parent and georeferenced predictions as ``patch_predictions.csv``, ``parent_predictions.csv`` and ``geo_predictions.csv`` (see the :doc:`Spot text </using-mapreader/step-by-step-guide/6-spot-text>` guide).

Each row is one image (or one prediction).
Geometries are written as `WKT <https://en.wikipedia.org/wiki/Well-known_text_representation_of_geometry>`__ strings and tuples (e.g. ``pixel_bounds``) are written as strings.

Patch classification predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When you run ``save_predictions``, MapReader adds three columns to your patch dataframe:

- ``predicted_label``: the name of the predicted label.
- ``pred``: the index of the predicted label.
- ``conf``: the model's confidence in the predicted label (the highest of the class probabilities).

e.g. ``infer_predictions_patch_df.csv``:

.. code-block:: text

    image_id,parent_id,image_path,shape,pixel_bounds,coordinates,crs,geometry,predicted_label,pred,conf
    patch-0-0-100-100-#map_74488689.png#.png,map_74488689.png,/path/to/patches/patch-0-0-100-100-#map_74488689.png#.png,"(100, 100, 3)","(0, 0, 100, 100)","(-4.83, 55.80, -4.82, 55.81)",EPSG:4326,"POLYGON ((-4.82 55.80, -4.82 55.81, -4.83 55.81, -4.83 55.80, -4.82 55.80))",no,0,0.98
    patch-100-0-200-100-#map_74488689.png#.png,map_74488689.png,/path/to/patches/patch-100-0-200-100-#map_74488689.png#.png,"(100, 100, 3)","(100, 0, 200, 100)","(-4.82, 55.80, -4.81, 55.81)",EPSG:4326,"POLYGON ((-4.81 55.80, -4.81 55.81, -4.82 55.81, -4.82 55.80, -4.81 55.80))",railspace,1,0.87

.. note:: ``coordinates``, ``crs`` and ``geometry`` are only present if your maps are georeferenced.

Saving predictions as an update to your metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can also add your predictions to your patch metadata by loading the predictions CSV file back into a ``MapImages`` object with ``add_metadata`` and re-saving it with ``convert_images(save=True)``.
This overwrites ``patch_df.csv`` with a version that contains the ``predicted_label``, ``pred`` and ``conf`` columns alongside your existing metadata.
See :ref:`Add predictions to metadata and save <add_preds_to_metadata>` for how to do this.

Text spotting predictions
~~~~~~~~~~~~~~~~~~~~~~~~~

Each row in the text spotting CSV files is one text prediction.
The first column is a row number and the ``image_id`` column gives the ID of the image the text was found on.

- ``patch_predictions.csv`` contains ``pixel_geometry`` and ``pixel_line`` in patch pixel coordinates, plus ``score`` and ``text``.
- ``parent_predictions.csv`` contains the same columns in parent pixel coordinates, plus ``patch_id``.
- ``geo_predictions.csv`` also contains ``geometry`` and ``line`` in real-world coordinates and the ``crs`` they are in.

e.g. ``geo_predictions.csv``:

.. code-block:: text

    ,image_id,pixel_geometry,pixel_line,score,patch_id,geometry,line,crs,text
    0,map_74488689.png,"POLYGON ((120 40, 180 40, 180 55, 120 55, 120 40))","LINESTRING (120 48, 180 48)",0.93,patch-100-0-200-100-#map_74488689.png#.png,"POLYGON ((-4.8188 55.8095, -4.8177 55.8095, -4.8177 55.8093, -4.8188 55.8093, -4.8188 55.8095))","LINESTRING (-4.8188 55.8094, -4.8177 55.8094)",EPSG:4326,STATION

If you pass ``centroid=True``, the geometry columns contain the centroid of each polygon and the original polygon is kept in a ``polygon`` column.

.. _output_geojson:

GeoJSON
-------

GeoJSON files contain georeferenced data and can be loaded directly into GIS software (e.g. QGIS) or back into MapReader.
They are only available if your maps are georeferenced.

Patches and parent images
~~~~~~~~~~~~~~~~~~~~~~~~~

There are two ways to save your patch and parent metadata as GeoJSON (see the :doc:`Load </using-mapreader/step-by-step-guide/2-load>` guide):

- ``MapImages.convert_images(save=True, save_format="geojson")`` saves ``parent_df.geojson`` and ``patch_df.geojson``.
- ``MapImages.save_patches_to_geojson()`` saves only your patches, as ``patches.geojson`` by default. This drops columns containing pixel information (e.g. ``pixel_bounds`` and any pixel stats) and lets you reproject your patches using the ``crs`` argument.

Each image is one feature, with its bounding box as the geometry and all other metadata in ``properties``.

e.g. ``patches.geojson``:

.. code-block:: json

    {
      "type": "FeatureCollection",
      "name": "patches",
      "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
      "features": [
        {
          "type": "Feature",
          "properties": {
            "image_id": "patch-0-0-100-100-#map_74488689.png#.png",
            "parent_id": "map_74488689.png",
            "image_path": "/path/to/patches/patch-0-0-100-100-#map_74488689.png#.png",
            "shape": "(100, 100, 3)",
            "coordinates": "(-4.83, 55.80, -4.82, 55.81)",
            "crs": "EPSG:4326"
          },
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[-4.82, 55.80], [-4.82, 55.81], [-4.83, 55.81], [-4.83, 55.80], [-4.82, 55.80]]]
          }
        }
      ]
    }

.. note:: The patch images themselves are **not** saved in these files, only their metadata and coordinates.

Text spotting predictions
~~~~~~~~~~~~~~~~~~~~~~~~~

Text spotting runners have two methods for saving to GeoJSON (see the :doc:`Spot text </using-mapreader/step-by-step-guide/6-spot-text>` guide):

- ``to_geojson`` saves all your georeferenced predictions. You need to run ``convert_to_coords`` first.
- ``search_results_to_geojson`` saves only the predictions that matched your search terms.

Each text prediction is one feature.
By default, the geometry is the polygon around the text in real-world coordinates; with ``centroid=True`` it is the polygon's centroid and the polygon is kept as WKT in a ``polygon`` property.

e.g. ``text_preds.geojson``:

.. code-block:: json

    {
      "type": "FeatureCollection",
      "name": "text_preds",
      "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
      "features": [
        {
          "type": "Feature",
          "properties": {
            "image_id": "map_74488689.png",
            "pixel_geometry": "POLYGON ((120 40, 180 40, 180 55, 120 55, 120 40))",
            "pixel_line": "LINESTRING (120 48, 180 48)",
            "score": 0.93,
            "patch_id": "patch-100-0-200-100-#map_74488689.png#.png",
            "line": "LINESTRING (-4.8188 55.8094, -4.8177 55.8094)",
            "crs": "EPSG:4326",
            "text": "STATION"
          },
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[-4.8188, 55.8095], [-4.8177, 55.8095], [-4.8177, 55.8093], [-4.8188, 55.8093], [-4.8188, 55.8095]]]
          }
        }
      ]
    }

If your maps are not georeferenced, use ``to_csv`` instead (see :ref:`above <output_csv>`).

.. _output_web_annotations:

Web Annotations
---------------

Web Annotations follow the W3C `Web Annotation Data Model <https://www.w3.org/TR/annotation-model/>`__, a standard for attaching information to a resource, or a region of one, such as part of an image.
MapReader saves each prediction as a Web Annotation linked to the image it was made on.

At the moment, each annotation points at the source image's IIIF Image service.
This means your maps must have been downloaded from IIIF using the :class:`~.download.iiif_downloader.IIIFDownloader` (so your ``parent_df`` has an ``iiif_image_id`` column), which is why the methods are called ``to_iiif_annotations``.

Web Annotations can be viewed in IIIF viewers.
Because they are in pixel coordinates, they can also be combined with a `Georeference Annotation <https://docs.allmaps.org/georeference-annotations>`__ for the same image to project your predictions into real-world coordinates.
Georeference Annotations follow the `IIIF Georeference Extension <https://iiif.io/api/extension/georef/>`__ and can be made with `Allmaps <https://allmaps.org/>`__.

There are two ``to_iiif_annotations`` methods:

- ``ClassifierContainer.to_iiif_annotations(set_name, parent_df, path_save)`` saves your patch classification predictions (see the :doc:`Infer </using-mapreader/step-by-step-guide/4-classify/infer>` guide). Your patch dataframe must have ``parent_id`` and ``pixel_bounds`` columns.
- ``to_iiif_annotations(path_save)`` on a text spotting runner saves your text predictions (see the :doc:`Spot text </using-mapreader/step-by-step-guide/6-spot-text>` guide). You need to run ``convert_to_parent_pixel_bounds`` first.

The output is a JSON file containing a list of Web Annotations, one per patch or text prediction.
Each annotation has:

- a ``target`` pointing at the source IIIF image service (``source.id``), with an ``SvgSelector`` giving the polygon in the parent image's **pixel coordinates**;
- a ``body`` containing the prediction.

Annotations are always in pixel coordinates, so no georeferencing is needed to create them.

Patch classification predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The polygon is the patch's bounding box, the motivation is ``"classifying"`` and the body contains the predicted label (``value``) and the model's confidence (``score``).

e.g. ``iiif_patch_preds.json``:

.. code-block:: json

    [
      {
        "@context": "http://www.w3.org/ns/anno.jsonld",
        "type": "Annotation",
        "motivation": "classifying",
        "body": {
          "type": "TextualBody",
          "format": "text/plain",
          "value": "railspace",
          "score": 0.87
        },
        "target": {
          "type": "SpecificResource",
          "source": {
            "id": "https://example.org/iiif/image/map_74488689",
            "type": "ImageService2"
          },
          "selector": {
            "type": "SvgSelector",
            "value": "<svg xmlns=\"http://www.w3.org/2000/svg\"><polygon points=\"200.00,0.00 200.00,100.00 100.00,100.00 100.00,0.00 200.00,0.00\"/></svg>"
          }
        }
      }
    ]

Text spotting predictions
~~~~~~~~~~~~~~~~~~~~~~~~~

The polygon is the bounding polygon of the text, the motivation is ``"supplementing"`` and the body contains the predicted text (``value``), the confidence score (``score``), the ID of the patch the text was found on (``patch_id``) and the text's baseline as a list of pixel coordinates (``line``), if your model predicts one.

e.g. ``iiif_text_preds.json``:

.. code-block:: json

    [
      {
        "@context": "http://www.w3.org/ns/anno.jsonld",
        "type": "Annotation",
        "motivation": "supplementing",
        "body": {
          "type": "TextualBody",
          "format": "text/plain",
          "value": "STATION",
          "score": 0.93,
          "patch_id": "patch-100-0-200-100-#map_74488689.png#.png",
          "line": [[120.0, 48.0], [180.0, 48.0]]
        },
        "target": {
          "type": "SpecificResource",
          "source": {
            "id": "https://example.org/iiif/image/map_74488689",
            "type": "ImageService2"
          },
          "selector": {
            "type": "SvgSelector",
            "value": "<svg xmlns=\"http://www.w3.org/2000/svg\"><polygon points=\"120.00,40.00 180.00,40.00 180.00,55.00 120.00,55.00 120.00,40.00\"/></svg>"
          }
        }
      }
    ]

.. TODO:: Link to Allmaps example docs here.

Pixels and geo-coordinates by module
------------------------------------

.. TODO:: Add a table of input/output formats showing what happens to pixels and geo-coordinates in each module.
