.. _GeoJSON_from_georeferenced_IIIF:

Saving GeoJSON output for georeferenced IIIF maps
=================================================

If your maps are georeferenced IIIF resources (for example, maps you have masked and georeferenced in `Allmaps <https://allmaps.org/>`__), MapReader can save its predictions as GeoJSON.
GeoJSON can be opened in GIS software such as QGIS, or in Python with geopandas.

This page shows the full workflow:

1. Download the georeferenced IIIF maps as GeoTIFFs with ``save_georeferenced_maps()``.
2. Load the GeoTIFFs. Their coordinates are read from the files.
3. Patchify the maps and run your model, either patch classification or text spotting.
4. Save the predictions as GeoJSON.

Each step is covered in more detail in the :doc:`Step-by-step Guide </using-mapreader/step-by-step-guide/index>`.
This page only shows what you need for georeferenced IIIF input.

.. note:: A runnable version of this workflow (using text spotting) is available in the `mapreader-examples repository <https://github.com/maps-as-data/mapreader-examples/blob/main/notebooks/geospatial/iiif_download/Pipeline.ipynb>`__.

1. Download the georeferenced maps
----------------------------------

Pass the URL of your georeferenced IIIF resource (e.g. an Allmaps manifest or Georeference Annotation) to the ``IIIFDownloader`` and call ``save_georeferenced_maps()``:

.. code-block:: python

    from mapreader import IIIFDownloader

    downloader = IIIFDownloader(
        "https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
        iiif_versions=3,
    )
    downloader.save_georeferenced_maps()

Georeferencing only exists in version 3 of the IIIF Presentation API, so your resource must be IIIF Presentation 3.

This saves, for each map:

- ``<id>.tif``: the whole image as a GeoTIFF;
- ``<id>_masked.tif``: the same GeoTIFF, masked to the area you drew in Allmaps;
- a row in ``maps/metadata.csv`` with the map's ``id``, ``iiif_uri`` and ``iiif_image_id``.

.. note:: Only first-order polynomial (affine) transformations are currently supported. If your georeference annotation uses another transformation type, ``save_georeferenced_maps()`` will raise an error.

See :doc:`/using-mapreader/step-by-step-guide/1-download` for more on the ``IIIFDownloader``.

2. Load the GeoTIFFs
--------------------

Load the masked GeoTIFFs and add the downloader's metadata:

.. code-block:: python

    from mapreader import loader

    my_files = loader("./maps/*_masked.tif")
    my_files.add_metadata("./maps/metadata.csv")

Because the maps are GeoTIFFs, MapReader reads each map's coordinates from the file when it is loaded (``add_geo_info()`` is called for you).
You do not need a separate coordinates column in your metadata.

You can check that your maps are georeferenced with:

.. code-block:: python

    parent_df, _ = my_files.convert_images()
    parent_df[["coordinates", "crs"]].head()

Coordinates are reprojected to ``EPSG:4326`` (WGS84).

3. Patchify the maps
--------------------

.. code-block:: python

    my_files.patchify_all(patch_size=1000, path_save="./patches_1000_pixel")

    parent_df, patch_df = my_files.convert_images(save=True)

Because the parents are georeferenced, each patch gets its own coordinates and polygon.
``convert_images(save=True)`` saves ``parent_df.csv`` and ``patch_df.csv``, which you will need below.

4a. Patch classification to GeoJSON
-----------------------------------

Run inference on your patches as described in :doc:`/using-mapreader/step-by-step-guide/4-classify/infer`, then save your predictions:

.. code-block:: python

    my_classifier.inference(set_name="infer")
    my_classifier.save_predictions(set_name="infer")

This saves a CSV file, ``infer_predictions_patch_df.csv``.
To turn it into GeoJSON, load your patches and their GeoTIFF parents into a new ``MapImages`` object, add the predictions as patch metadata, and save the patches to GeoJSON:

.. code-block:: python

    from mapreader import load_patches

    my_maps = load_patches(
        patch_paths="./patches_1000_pixel/*png",
        parent_paths="./maps/*_masked.tif",
        add_geo_info=True,
    )

    my_maps.add_metadata(
        "./infer_predictions_patch_df.csv",
        tree_level="patch",
        usecols=["image_id", "predicted_label", "pred", "conf"],
    )

    my_maps.save_patches_to_geojson("infer_predictions.geojson")

``add_geo_info=True`` reads the coordinates from the GeoTIFF parents again, so each patch gets its polygon back.
``usecols`` adds only the prediction columns, so the patch geometry stays as it is.

The GeoJSON file has one feature per patch.
The geometry is the patch's polygon in ``EPSG:4326``, and the properties include ``predicted_label``, ``pred`` and ``conf``.
To save in another CRS, pass ``crs`` (e.g. ``crs="EPSG:27700"``).

4b. Text spotting to GeoJSON
----------------------------

Text spotting runners take the ``patch_df`` and ``parent_df`` from step 3.
Here we use the ``MapTextRunner``, but the same steps apply to MapReader's other text spotting runners.
See :doc:`/using-mapreader/step-by-step-guide/6-spot-text` for how to set up each runner.

.. code-block:: python

    from mapreader import MapTextRunner

    my_runner = MapTextRunner(
        patch_df,
        parent_df,
        cfg_file="path/to/config.yaml",
        weights_file="path/to/weights.pth",
    )

    my_runner.run_all()
    my_runner.convert_to_parent_pixel_bounds()
    my_runner.convert_to_coords()

    my_runner.to_geojson("text_preds.geojson")

``convert_to_coords()`` uses the coordinates in your ``parent_df`` to turn each text prediction's pixel bounds into a polygon in real-world coordinates.
It needs a ``coordinates`` column in ``parent_df``, which you get from loading GeoTIFFs in step 2.

The GeoJSON file has one feature per text prediction.
The geometry is the polygon around the text, and the properties include ``text`` (the recognised text, for runners that recognise text), ``score`` and ``patch_id``.
To save the centre point of each polygon instead, use ``to_geojson("text_preds.geojson", centroid=True)``.

Linking back to the IIIF image
------------------------------

The ``iiif_uri`` and ``iiif_image_id`` columns from the downloader's ``metadata.csv`` are kept on your parent images.
You can use them to find the source IIIF image for each map.

If you would rather keep predictions in the IIIF image's pixel space (for use in a IIIF viewer), you can save them as IIIF Web Annotations instead of GeoJSON.
See ``to_iiif_annotations`` in :doc:`/using-mapreader/step-by-step-guide/4-classify/infer` (patch classification) and :doc:`/using-mapreader/step-by-step-guide/6-spot-text` (text spotting).
