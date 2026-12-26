Viewing IIIF annotations in Mirador
===================================

If your maps were downloaded from IIIF, you can save your text spotting predictions as IIIF annotations using ``to_iiif_annotations`` (see :ref:`Saving to IIIF Web Annotations <saving-iiif-annotations>`).
This page shows how to view those annotations on top of the original map image in `Mirador <https://projectmirador.org/>`__, an open-source IIIF viewer.

.. note:: You do not need to install anything extra to follow this example. Mirador runs in your web browser and is loaded from the web.

Why a wrapper is needed
-----------------------

``to_iiif_annotations`` saves a JSON file containing a list of `W3C Web Annotations <https://www.w3.org/TR/annotation-model/>`__.
Each annotation targets the IIIF Image API service of the map it belongs to, with the text polygon given in pixel coordinates of the full-size image.

Mirador cannot open this file directly, because it:

- opens IIIF **manifests**, not lists of annotations, and
- only shows annotations that target a **canvas** in that manifest, not an image service.

The code below wraps your annotations in a small IIIF Presentation API 3 manifest.
For each map, it creates a canvas with the same size as the full-size image (so the pixel coordinates line up), paints the IIIF image onto it, and points your annotations at that canvas.

Creating the manifest
---------------------

First, save your predictions as IIIF annotations:

.. code-block:: python

    _ = my_runner.convert_to_parent_pixel_bounds()
    my_runner.to_iiif_annotations("iiif_text_preds.json")

Then copy the following function into your notebook or script:

.. code-block:: python

    import copy
    import json
    import pathlib
    import urllib.request


    def make_mirador_manifest(annotations_path, out_dir, base_url):
        """Wrap MapReader's IIIF annotations in a IIIF manifest that Mirador can open."""
        out_dir = pathlib.Path(out_dir)
        (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
        base_url = base_url.rstrip("/")

        with open(annotations_path) as f:
            annotations = json.load(f)

        # Group the annotations by the IIIF image they belong to
        by_image = {}
        for anno in annotations:
            by_image.setdefault(anno["target"]["source"]["id"], []).append(anno)

        canvases = []
        for i, (image_id, annos) in enumerate(by_image.items()):
            # MapReader's predictions are in the pixel space of the full-size image,
            # so the canvas gets the full image size from the image's info.json
            with urllib.request.urlopen(f"{image_id}/info.json", timeout=60) as r:
                info = json.load(r)
            width, height = info["width"], info["height"]
            is_v3 = info.get("type") == "ImageService3"

            canvas_id = f"{base_url}/canvas/{i}"
            page_id = f"{base_url}/annotations/{i}.json"

            # Mirador shows annotations that target a canvas, not an image service
            items = []
            for j, anno in enumerate(annos):
                anno = copy.deepcopy(anno)
                anno.pop("@context", None)
                anno["id"] = f"{page_id}#{j}"
                anno["target"]["source"] = {"id": canvas_id, "type": "Canvas"}
                items.append(anno)

            page = {
                "@context": "http://iiif.io/api/presentation/3/context.json",
                "id": page_id,
                "type": "AnnotationPage",
                "items": items,
            }
            with open(out_dir / "annotations" / f"{i}.json", "w") as f:
                json.dump(page, f)

            canvases.append(
                {
                    "id": canvas_id,
                    "type": "Canvas",
                    "label": {"none": [image_id.rsplit("/", 1)[-1]]},
                    "width": width,
                    "height": height,
                    "items": [
                        {
                            "id": f"{canvas_id}/page",
                            "type": "AnnotationPage",
                            "items": [
                                {
                                    "id": f"{canvas_id}/image",
                                    "type": "Annotation",
                                    "motivation": "painting",
                                    "target": canvas_id,
                                    "body": {
                                        "id": f"{image_id}/full/{'max' if is_v3 else 'full'}/0/default.jpg",
                                        "type": "Image",
                                        "format": "image/jpeg",
                                        "width": width,
                                        "height": height,
                                        "service": [
                                            {
                                                "id": image_id,
                                                "type": "ImageService3" if is_v3 else "ImageService2",
                                                "profile": "level1",
                                            }
                                        ],
                                    },
                                }
                            ],
                        }
                    ],
                    "annotations": [{"id": page_id, "type": "AnnotationPage"}],
                }
            )

        manifest = {
            "@context": "http://iiif.io/api/presentation/3/context.json",
            "id": f"{base_url}/manifest.json",
            "type": "Manifest",
            "label": {"en": ["MapReader text predictions"]},
            "items": canvases,
        }
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

And run it:

.. code-block:: python

    make_mirador_manifest(
        "iiif_text_preds.json",
        out_dir="mirador",
        base_url="http://localhost:8000",
    )

This creates a ``mirador`` folder containing ``manifest.json`` and one annotation page per map in ``mirador/annotations/``.

The ``base_url`` is the address the folder will be served from.
Mirador fetches the annotation pages using the ids in the manifest, so ``base_url`` must match where you serve the files (see below).
If you later put the folder on a web server, re-run the function with that server's address.

.. note:: The function fetches each map's ``info.json`` from its IIIF server to get the full image size, so you need an internet connection when you run it.

Opening the manifest in Mirador
-------------------------------

Save the following as ``index.html`` inside the ``mirador`` folder:

.. code-block:: html

    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8">
        <title>MapReader predictions in Mirador</title>
        <style>body { margin: 0; } #viewer { position: absolute; inset: 0; }</style>
      </head>
      <body>
        <div id="viewer"></div>
        <script src="https://unpkg.com/mirador@4.3.0/dist/mirador.min.js"></script>
        <script>
          Mirador.viewer({
            id: "viewer",
            windows: [{
              manifestId: new URL("manifest.json", window.location.href).href,
              sideBarOpen: true,
              sideBarPanel: "annotations",
              highlightAllAnnotations: true,
            }],
          });
        </script>
      </body>
    </html>

Then serve the folder with Python's built-in web server:

.. code-block:: bash

    cd mirador
    python -m http.server 8000

and open http://localhost:8000 in your web browser.

Mirador will show your map with an outline around each text prediction.
The annotations panel on the left lists the predicted text; click an entry to highlight it on the map.
If your predictions cover more than one map, use the arrows below the image to move between them.

.. note:: You need to serve the folder over HTTP rather than opening ``index.html`` directly from your file system, because browsers block web pages opened from files from loading other local files.

What the annotations contain
----------------------------

Each annotation's body has the predicted text in ``value`` (shown by Mirador), as well as MapReader's ``score``, ``patch_id`` and ``line`` (the text's centre line, in pixel coordinates).
Mirador ignores these extra fields, but they are kept in the annotation pages, so other tools can use them.
