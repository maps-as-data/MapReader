Viewing IIIF annotations on a web map with Leaflet
==================================================

If your maps were downloaded from IIIF, you can save your text spotting predictions as IIIF annotations using ``to_iiif_annotations`` (see the "Saving to IIIF Web Annotations" section of :doc:`/using-mapreader/step-by-step-guide/6-spot-text`).
These annotations are in the pixel coordinates of the map image.

This page shows how to put them on a web map, on top of a modern basemap, using `Leaflet <https://leafletjs.com/>`__.
To do this, you need a **georeference annotation** for each map, which says how the map's pixels relate to real-world coordinates.
You can make one, or find an existing one, using `Allmaps <https://allmaps.org/>`__.

.. note:: You do not need to install anything extra to follow this example. The conversion only uses ``numpy`` (which is installed with MapReader) and Python's standard library, and Leaflet runs in your web browser and is loaded from the web.

How it works
------------

``to_iiif_annotations`` saves a JSON file containing an annotation page with a list of `W3C Web Annotations <https://www.w3.org/TR/annotation-model/>`__.
Each annotation targets the IIIF Image API service of the map it belongs to, with the text polygon given as an SVG ``<polygon>`` in pixel coordinates of the full-size image.

A georeference annotation (see the `IIIF Georeference Extension <https://iiif.io/api/extension/georef/>`__) targets the same IIIF image.
It contains a list of ground control points (GCPs), each of which links a pixel on the map to a longitude and latitude, and the type of transformation to use between them.

The code below:

1. reads your MapReader annotations and the georeference annotation(s),
2. matches them up using the IIIF image id,
3. fits a transformation from pixel coordinates to longitude/latitude using the GCPs, and
4. saves the text polygons, now in longitude/latitude, as a GeoJSON file, with the predicted text and score as properties.

Leaflet (and most other web mapping and GIS tools) can then display the GeoJSON file directly.

.. note:: Only first order polynomial (affine) transformations are supported, the same as for :class:`~.download.iiif_downloader.IIIFDownloader`. This is the default in Allmaps. If your georeference annotation uses a different transformation (e.g. thin plate spline), the code will raise an error.

Converting the annotations to GeoJSON
-------------------------------------

First, save your predictions as IIIF annotations:

.. code-block:: python

    _ = my_runner.convert_to_parent_pixel_bounds()
    my_runner.to_iiif_annotations("iiif_text_preds.json")

Then copy the following function into your notebook or script:

.. code-block:: python

    import json
    import re
    import urllib.request

    import numpy as np


    def iiif_annotations_to_geojson(annotations_path, georef, out_path):
        """Convert MapReader's IIIF annotations to GeoJSON using georeference annotations."""
        with open(annotations_path) as f:
            annotations = json.load(f)
        # MapReader saves an annotation page (older versions saved a plain list)
        if isinstance(annotations, dict):
            annotations = annotations["items"]

        # The georeference annotation(s) can be a URL or a local file
        if georef.startswith(("http://", "https://")):
            with urllib.request.urlopen(georef, timeout=60) as r:
                georef = json.load(r)
        else:
            with open(georef) as f:
                georef = json.load(f)

        # Allmaps gives either one annotation or an annotation page containing several
        georef_annotations = georef["items"] if georef["type"] == "AnnotationPage" else [georef]

        # Fit a pixel -> (lon, lat) transformation for each georeferenced IIIF image
        transforms = {}
        for georef_anno in georef_annotations:
            image_id = georef_anno["target"]["source"]["id"].rstrip("/")
            transformation = georef_anno["body"].get("transformation", {"type": "polynomial"})
            if transformation["type"] != "polynomial" or transformation.get("options", {}).get("order", 1) != 1:
                raise ValueError(f"Only first order polynomial transformations are supported ({image_id}).")

            gcps = georef_anno["body"]["features"]
            if len(gcps) < 3:
                raise ValueError(f"At least 3 GCPs are needed ({image_id}).")

            pixels = np.array([gcp["properties"]["resourceCoords"] for gcp in gcps], dtype=float)
            lonlats = np.array([gcp["geometry"]["coordinates"] for gcp in gcps], dtype=float)
            # Solve [x, y, 1] @ coeffs = [lon, lat] using least squares
            A = np.column_stack([pixels, np.ones(len(pixels))])
            transforms[image_id] = np.linalg.lstsq(A, lonlats, rcond=None)[0]

        features = []
        skipped = set()
        for anno in annotations:
            image_id = anno["target"]["source"]["id"].rstrip("/")
            if image_id not in transforms:
                skipped.add(image_id)
                continue

            # Read the pixel coordinates from the SVG polygon
            svg = anno["target"]["selector"]["value"]
            points = re.search(r'points="([^"]+)"', svg).group(1)
            pixels = np.array([p.split(",") for p in points.split()], dtype=float)

            A = np.column_stack([pixels, np.ones(len(pixels))])
            lonlats = A @ transforms[image_id]

            body = anno["body"]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "text": body.get("value"),
                        "score": body.get("score"),
                        "patch_id": body.get("patch_id"),
                        "iiif_image_id": image_id,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [lonlats.tolist()]},
                }
            )

        for image_id in skipped:
            print(f"[WARNING] No georeference annotation found for {image_id}, skipping.")

        with open(out_path, "w") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)
        print(f"[INFO] Saved {len(features)} text predictions to {out_path}")

And run it, giving the path to your annotations, the georeference annotation(s) and the file to save:

.. code-block:: python

    import pathlib

    pathlib.Path("leaflet").mkdir(exist_ok=True)

    iiif_annotations_to_geojson(
        "iiif_text_preds.json",
        georef="https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a",
        out_path="leaflet/text_preds.geojson",
    )

This creates a ``leaflet`` folder containing ``text_preds.geojson``.

The ``georef`` argument can be the URL of an Allmaps annotation (for a single map, e.g. ``https://annotations.allmaps.org/maps/...``, or for all the georeferenced maps in a IIIF manifest, e.g. ``https://annotations.allmaps.org/manifests/...``) or the path to a georeference annotation saved on your computer.
If your predictions cover maps that are not in the georeference annotation(s), they are skipped and a warning is printed.

.. note:: If the georeference annotation has more than three GCPs, the transformation is a best (least squares) fit through them, so the GCPs themselves may not be matched exactly. This is the same as for :class:`~.download.iiif_downloader.IIIFDownloader`.

Showing the GeoJSON in Leaflet
------------------------------

Save the following as ``index.html`` inside the ``leaflet`` folder:

.. code-block:: html

    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8">
        <title>MapReader predictions in Leaflet</title>
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
        <style>body { margin: 0; } #map { position: absolute; inset: 0; }</style>
      </head>
      <body>
        <div id="map"></div>
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <script>
          const map = L.map("map");
          L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
            maxZoom: 19,
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
          }).addTo(map);

          fetch("text_preds.geojson")
            .then((response) => response.json())
            .then((geojson) => {
              const layer = L.geoJSON(geojson, {
                style: { color: "red", weight: 2, fillOpacity: 0.1 },
                onEachFeature: (feature, polygon) => {
                  const { text, score } = feature.properties;
                  polygon.bindTooltip(text);
                  polygon.bindPopup(`<b>${text}</b><br>Score: ${score.toFixed(2)}`);
                },
              }).addTo(map);
              map.fitBounds(layer.getBounds());
            });
        </script>
      </body>
    </html>

Then serve the folder with Python's built-in web server:

.. code-block:: bash

    cd leaflet
    python -m http.server 8000

and open http://localhost:8000 in your web browser.

Leaflet will show an OpenStreetMap basemap with an outline around each text prediction.
Hover over an outline to see the predicted text, or click it to see the text and its score.

.. note:: You need to serve the folder over HTTP rather than opening ``index.html`` directly from your file system, because browsers block web pages opened from files from loading other local files.

Because ``text_preds.geojson`` is a standard GeoJSON file, you can also open it in other tools, such as `QGIS <https://qgis.org/>`__ or `geojson.io <https://geojson.io/>`__.

Optional: showing the georeferenced map
---------------------------------------

To check your predictions against the map they came from, you can also show the georeferenced map itself between the basemap and the text polygons, using the `Allmaps plugin for Leaflet <https://allmaps.org/>`__.
The plugin reads the same georeference annotation, loads the map image from its IIIF server and warps it into place in your browser.

To do this, replace your ``index.html`` with the following, changing ``georefUrl`` to the georeference annotation you used above:

.. code-block:: html

    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8">
        <title>MapReader predictions in Leaflet</title>
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
        <style>body { margin: 0; } #map { position: absolute; inset: 0; }</style>
      </head>
      <body>
        <div id="map"></div>
        <script type="module">
          import L from "https://esm.sh/leaflet@1.9.4";
          import { WarpedMapLayer } from "https://esm.sh/@allmaps/leaflet@1.0.0-beta.55?deps=leaflet@1.9.4";

          const georefUrl = "https://annotations.allmaps.org/manifests/a0d6d3379cfd9f0a";

          const map = L.map("map", { zoomAnimationThreshold: 1 });
          L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
            maxZoom: 19,
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
          }).addTo(map);

          const geojson = await fetch("text_preds.geojson").then((response) => response.json());
          const layer = L.geoJSON(geojson, {
            style: { color: "red", weight: 2, fillOpacity: 0.1 },
            onEachFeature: (feature, polygon) => {
              const { text, score } = feature.properties;
              polygon.bindTooltip(text);
              polygon.bindPopup(`<b>${text}</b><br>Score: ${score.toFixed(2)}`);
            },
          }).addTo(map);
          map.fitBounds(layer.getBounds());

          // Add the warped map after the map's view has been set
          const warpedMapLayer = new WarpedMapLayer().addTo(map);
          await warpedMapLayer.addGeoreferenceAnnotationByUrl(georefUrl);
        </script>
      </body>
    </html>

Your text polygons should now sit on top of the text on the warped map.

.. note:: The Allmaps plugin for Leaflet is still in beta, so this example pins a specific version. It needs a browser that supports WebGL2.
