"""Write SYNTHETIC patch-classification output for the interactive tutorial.

Shaped like MapReader's `post_processing_patch_df.geojson` (image_id, parent_id,
pixel_bounds, predicted_label, conf), laid over central Glasgow. Railspace
probabilities follow a few hand-drawn lines plus noise. This is demo data only:
in the real setup a CI job would run a notebook and export genuine predictions.

    python3 scripts/make_demo_data.py
"""

import json
import math
import random
from pathlib import Path

random.seed(7)
OUT = Path(__file__).resolve().parent.parent / "public" / "data" / "demo-predictions.geojson"

# bbox (lon/lat) and patch size in degrees (~250 m)
W, S, E, N = -4.32, 55.835, -4.19, 55.885
DX, DY = 0.004, 0.00225

# rough "rail corridors" as polylines (lon, lat)
LINES = [
    [(-4.32, 55.852), (-4.27, 55.858), (-4.25, 55.860), (-4.19, 55.871)],
    [(-4.255, 55.885), (-4.257, 55.870), (-4.258, 55.860), (-4.262, 55.835)],
    [(-4.25, 55.860), (-4.22, 55.852), (-4.19, 55.846)],
]


def seg_dist(p, a, b):
    (px, py), (ax, ay), (bx, by) = p, a, b
    # scale lon to make distances roughly isotropic at this latitude
    k = math.cos(math.radians(55.86))
    px, ax, bx = px * k, ax * k, bx * k
    dx, dy = bx - ax, by - ay
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def dist(p):
    return min(seg_dist(p, a, b) for line in LINES for a, b in zip(line, line[1:]))


features = []
cols = round((E - W) / DX)
rows = round((N - S) / DY)
for r in range(rows):
    for c in range(cols):
        x0, y1 = W + c * DX, N - r * DY
        x1, y0 = x0 + DX, y1 - DY
        d = dist(((x0 + x1) / 2, (y0 + y1) / 2))
        p = 1 / (1 + math.exp((d - 0.0016) / 0.00045))  # close to a line -> high prob
        p = min(0.995, max(0.005, p + random.gauss(0, 0.08)))
        label = "railspace" if p >= 0.5 else "no"
        px = (c * 400, r * 400, (c + 1) * 400, (r + 1) * 400)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "image_id": f"patch-{px[0]}-{px[1]}-{px[2]}-{px[3]}-#demo_glasgow.png#.png",
                    "parent_id": "demo_glasgow.png",
                    "pixel_bounds": str(px),
                    "predicted_label": label,
                    "conf": round(p if label == "railspace" else 1 - p, 4),
                    "railspace_prob": round(p, 4),
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
                },
            }
        )

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"type": "FeatureCollection", "name": "demo_predictions", "features": features}))
print(f"wrote {len(features)} patches to {OUT}")
