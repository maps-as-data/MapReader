Accessing maps via TileServers
==============================

Many libraries and other services publish georeferenced maps as XYZ (or 'slippy map') tile layers.
A tile layer is one continuous image of the whole collection, cut into small square tiles.
To download maps from a tile layer, MapReader needs two things:

1. The XYZ URL of the tile layer, e.g. ``https://mapseries-tilesets.s3.amazonaws.com/ten_mile/general/{z}/{x}/{y}.png``.
2. A metadata file, if you want to use the ``SheetDownloader``.

The metadata file tells MapReader where each map sheet sits in the tile layer, so that it can cut the layer back into individual sheets and keep information about each one (e.g. its name and publication date).

.. note:: If you only want to download an area and don't need it split into map sheets, you can use the ``Downloader`` instead, which needs no metadata file. See :doc:`/using-mapreader/step-by-step-guide/1-download`.

What the metadata file must contain
-----------------------------------

The metadata file is a `GeoJSON <https://geojson.org/>`__ file with one feature per map sheet.

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Required?
     - What it is for
   * - ``geometry``
     - **Yes**
     - The outline of the sheet, as a ``Polygon`` or ``MultiPolygon``. Used to work out which tiles to download and to search for sheets by location.
   * - CRS
     - **Yes**
     - Coordinates must be in WGS84 (``EPSG:4326``), i.e. longitude and latitude.
   * - ``IMAGE``
     - **Yes**, to download
     - A name for the sheet. Downloaded sheets are saved as ``map_<IMAGE>.png``. If several sheets share a name, ``_1``, ``_2``, etc. are added.
   * - ``IMAGEURL``
     - No
     - A link to the sheet (e.g. its catalogue record). Copied to the ``url`` column of your downloaded ``metadata.csv``.
   * - ``published_date``
     - No
     - The publication year as a number. Needed to search or plot sheets by date. Alternatively, pass the name of any other field containing years as ``date_col``.
   * - ``WFS_TITLE``
     - No
     - Used by older metadata files (e.g. from the NLS) to hold the publication date in the form ``"..., Published: 1896"``.
   * - ``id``
     - No
     - An ID of the form ``<text>.<number>``, e.g. ``sheet.12``. Needed only for the ``query_map_sheets_by_wfs_ids`` and ``download_map_sheets_by_wfs_ids`` methods.

Any other fields are kept, and can be searched with ``query_map_sheets_by_string`` or copied to your downloaded ``metadata.csv`` using ``metadata_to_save``.

A minimal metadata file looks like this:

.. code-block:: json

    {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-3.3, 55.9], [-3.2, 55.9], [-3.2, 56.0], [-3.3, 56.0], [-3.3, 55.9]]]
                },
                "properties": {
                    "id": "sheet.1",
                    "IMAGE": "edinburgh_1",
                    "IMAGEURL": "https://example.org/maps/edinburgh_1",
                    "published_date": 1896
                }
            }
        ]
    }

GeoJSON files without a ``crs`` member, like this one, are read as WGS84.

Creating the metadata file
--------------------------

You don't need to write the metadata file by hand.
MapReader can create it from data you may already have, or from a regular grid.

From a file of sheet outlines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many collections have a sheet index: a shapefile, GeoJSON or GeoPackage file with the outline of each sheet.
These are often available from the collection's curators, or you can draw one yourself in a GIS such as `QGIS <https://qgis.org/>`__.

Use ``create_sheet_metadata`` to turn it into a metadata file, telling it which of your columns hold the sheet name, link and date:

.. code-block:: python

    from mapreader import create_sheet_metadata

    create_sheet_metadata(
        "path/to/sheet_index.shp",
        output_path="metadata.json",
        name_col="SHEET_NO",   # becomes IMAGE
        url_col="CATALOGUE",   # becomes IMAGEURL (optional)
        date_col="YEAR",       # becomes published_date (optional)
    )

This will:

- reproject the outlines to WGS84 (``EPSG:4326``), whatever CRS your file uses;
- add an ``id`` to each sheet (``sheet.1``, ``sheet.2``, etc.);
- replace characters that can't be used in file names (e.g. ``/``) in sheet names;
- read a year from dates or text such as ``"1896-05-01"`` or ``"Published 1896"``;
- keep your other columns (pass ``keep_columns=False``, or a list of column names, to change this).

If your file has no CRS, pass the CRS of its coordinates, e.g. ``crs="EPSG:27700"`` for British National Grid.
You can also pass a GeoDataFrame instead of a file path.

From a grid
~~~~~~~~~~~

If your tile layer has no sheet index, you can split the area you are interested in into a regular grid and treat each cell as a sheet, using ``create_grid_sheet_metadata``:

.. code-block:: python

    from mapreader import create_grid_sheet_metadata

    create_grid_sheet_metadata(
        bounds=(-3.3, 55.9, -3.1, 56.0),  # (min_lon, min_lat, max_lon, max_lat)
        cell_size=0.05,                    # in degrees
        output_path="metadata.json",
    )

Cells are named ``sheet_r<row>_c<col>``, counting rows from the top.
To use cells measured in metres, give ``bounds`` and ``cell_size`` in a projected CRS and pass it as ``crs``, e.g. ``crs="EPSG:27700"``.

Checking a metadata file
~~~~~~~~~~~~~~~~~~~~~~~~

If you have a metadata file from somewhere else, you can check it with ``validate_sheet_metadata``, which returns a list of problems (an empty list means the file is fine):

.. code-block:: python

    from mapreader import validate_sheet_metadata

    validate_sheet_metadata("path/to/metadata.json")

The ``SheetDownloader`` also runs this check and prints a warning for each problem when you load a metadata file.

Using the metadata file
-----------------------

Once you have your metadata file and the XYZ URL of your tile layer, create a ``SheetDownloader``:

.. code-block:: python

    from mapreader import SheetDownloader

    my_ts = SheetDownloader(
        metadata_path="metadata.json",
        download_url="https://example.org/tiles/{z}/{x}/{y}.png",
    )

See :doc:`/using-mapreader/step-by-step-guide/1-download` for how to search for and download map sheets.

National Library of Scotland
----------------------------

The National Library of Scotland (NLS) makes many of its georeferenced map layers available as XYZ tile layers.
`This page <https://maps.nls.uk/guides/georeferencing/layers-list/>`__ lists some of the most popular layers, with links to their XYZ URLs.

For example, to use the "Ordnance Survey - 10 mile, General, 1955 - 1:633,600" layer, you would look up its XYZ URL (``https://mapseries-tilesets.s3.amazonaws.com/ten_mile/general/{z}/{x}/{y}.png``) and use it with a metadata file for that layer:

.. code-block:: python

    from mapreader import SheetDownloader

    my_ts = SheetDownloader(
        metadata_path="path/to/metadata.json",
        download_url="https://mapseries-tilesets.s3.amazonaws.com/ten_mile/general/{z}/{x}/{y}.png",
    )

Metadata files for the `OS one-inch 2nd edition maps <https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/index.html>`__ and `OS six-inch 1st edition maps for Scotland <https://mapseries-tilesets.s3.amazonaws.com/os/6inchfirst/index.html>`__ are provided in the ``nls_metadata`` folder of the MapReader repository.
For other layers, see the NLS's guide to `accessing their layers and metadata <https://maps.nls.uk/guides/georeferencing/layers-urls/>`__; sheet outlines downloaded from there can be turned into a metadata file with ``create_sheet_metadata``.

Please note the re-use terms for each layer, as these vary.
