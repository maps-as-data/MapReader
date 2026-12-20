Accessing maps via IIIF
=======================

Many libraries, archives and museums publish their digitised maps through `IIIF <https://iiif.io/>`__ (the International Image Interoperability Framework).
MapReader can download these maps with its ``IIIFDownloader`` class.

The ``IIIFDownloader`` needs a URL (or a local copy) of a IIIF JSON document that describes your maps.
Which document you need depends on whether you want to use your maps as plain images or as georeferenced maps:

- **Non-georeferenced maps** - use the **IIIF manifest** from the library catalogue and download with ``save_maps``.
- **Georeferenced maps** - use the **Allmaps Georeference Annotation** that you create in `Allmaps <https://allmaps.org/>`__ and download with ``save_georeferenced_maps``.

This page explains where to find each URL.
For how to use the downloader once you have them, see :ref:`Download_IIIF` in the step-by-step guide.

Getting the IIIF manifest URL from a library catalogue
------------------------------------------------------

Use this route if you want to download map images without coordinates (e.g. to run patch classification on whole sheets).

A IIIF manifest is a JSON document that describes a digitised object (e.g. a map sheet or an atlas) and links to its images on a IIIF Image server.
Most catalogues that support IIIF link to the manifest from each item's page. To find it:

1. Find your map in the library's online catalogue or digital collections viewer.
2. Look for a link to the IIIF manifest. It is often shown as:

   - the IIIF logo (sometimes as a drag-and-drop icon), or
   - a "IIIF manifest" link, or a "Share", "Download" or "Embed" menu that includes one.

3. Copy the link. The URL often ends in ``manifest`` or ``manifest.json``. If you open it in your browser, you should see a JSON document with an ``@context`` field that mentions ``iiif.io/api/presentation``.

If the catalogue does not show a link, check the library's help pages for "IIIF". Some libraries document a URL pattern for building manifest URLs from item identifiers.

You can then pass the manifest URL to the ``IIIFDownloader`` and save the images with ``save_maps``:

.. code-block:: python

    from mapreader import IIIFDownloader

    downloader = IIIFDownloader(
        "https://example.org/iiif/item/manifest.json",
        iiif_versions="infer",
    )
    downloader.save_maps()

MapReader supports manifests that follow version `2 <https://iiif.io/api/presentation/2.1/>`__ or `3 <https://iiif.io/api/presentation/3.0/>`__ of the IIIF Presentation API.
The version is shown in the manifest's ``@context`` field. If you are unsure, leave ``iiif_versions="infer"``.

.. note:: A manifest from a catalogue gives you images only, not coordinates. To get georeferenced GeoTIFFs, georeference the map in Allmaps first (see below).

Getting the Allmaps annotation URL for a georeferenced map
----------------------------------------------------------

Use this route if you want georeferenced GeoTIFFs, so that your patches and predictions have real-world coordinates.

`Allmaps <https://allmaps.org/>`__ is a set of open-source tools for georeferencing IIIF maps in the browser.
Allmaps stores the result as a **Georeference Annotation**: a IIIF (Presentation API 3) JSON document that holds the mask and the ground control points (GCPs) for each map.
MapReader reads this annotation to build georeferenced GeoTIFFs.

To create the annotation and get its URL:

1. Get the IIIF manifest URL (or IIIF Image URL) for your map, as described above.
2. Open the `Allmaps Editor <https://editor.allmaps.org/>`__ and paste the URL.
3. **Mask** the map: draw a polygon around the area of the map you want to keep (e.g. leave out the margins, legend and title). MapReader uses this polygon to make the masked copy of each map.
4. **Georeference** the map: add ground control points by linking points on the map image to the same places on the base map.
5. Copy the Georeference Annotation URL that Allmaps shows for your map. These URLs start with ``https://annotations.allmaps.org/``, for example ``https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a``.

Allmaps saves your work as you go, so the annotation URL always returns the latest mask and GCPs.
If the map has been georeferenced in Allmaps already (by you or someone else), opening its manifest in the Allmaps Editor shows the existing annotation, and you can use that URL directly.

You can then pass the annotation URL to the ``IIIFDownloader`` and save GeoTIFFs with ``save_georeferenced_maps``:

.. code-block:: python

    from mapreader import IIIFDownloader

    downloader = IIIFDownloader(
        "https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
        iiif_versions=3,
    )
    downloader.save_georeferenced_maps()

For each map, this saves an unmasked GeoTIFF and a masked GeoTIFF (``*_masked.tif``) that keeps only the area inside your mask polygon.
MapReader skips annotations in the document that are not georeference annotations.

Supported transformations
~~~~~~~~~~~~~~~~~~~~~~~~~

Allmaps lets you pick a transformation type, which controls how the GCPs are used to warp the map (e.g. polynomial, thin plate spline, projective or Helmert).

MapReader currently supports only **first-order polynomial** transformations (``"type": "polynomial"`` with ``"order": 1``), which is an affine transformation and the Allmaps default.
If an annotation uses any other transformation, ``save_georeferenced_maps`` raises an error.
To use such a map, change its transformation back to first-order polynomial in Allmaps.

Support for more transformation types is tracked in `issue #560 <https://github.com/maps-as-data/MapReader/issues/560>`__.

.. note:: Allmaps needs at least three GCPs for a first-order polynomial transformation. More GCPs, spread across the map, usually give a better result.
