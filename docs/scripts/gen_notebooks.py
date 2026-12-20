"""Render example notebooks from mapreader-examples as docs pages.

For every entry in src/data/examples.yaml with a `notebook:` path, read the .ipynb from a
shallow clone of mapreader-examples and write src/content/docs/examples/<id>.md: the notebook's text and code (and any
saved outputs), under a header with links to run it in the cloud, run it locally, or
download it. Notebooks are only read as JSON, never executed.

    python scripts/gen_notebooks.py                 # latest commit on main (cloned into .cache/)
    python scripts/gen_notebooks.py --ref <tag|sha> # a fixed version (or set MAPREADER_EXAMPLES_REF)
    python scripts/gen_notebooks.py --offline       # use the existing clone, no network

Every link (page source, Colab, Binder, GitHub, download) is pinned to the same commit, so the
page and the notebook people open always match. mapreader-examples has no release tags yet;
once it does, a release of these docs can pin its examples by setting MAPREADER_EXAMPLES_REF
(e.g. in the Read the Docs build) instead of following main.

Pages are generated at build time, like the API reference, and are not committed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = "maps-as-data/mapreader-examples"
BRANCH = "main"
SITE = Path(__file__).resolve().parent.parent
CLONE = SITE / ".cache" / "mapreader-examples"  # shallow clone, see checkout()
OUT = SITE / "src" / "content" / "docs" / "examples"
IMG_OUT = SITE / "public" / "notebook-outputs"  # images from saved outputs, if any

# set by main() once the commit is known
REF = BRANCH
RAW = BLOB = ""


def set_ref(ref: str) -> None:
    global REF, RAW, BLOB
    REF = ref
    RAW = f"https://raw.githubusercontent.com/{REPO}/{ref}/"
    BLOB = f"https://github.com/{REPO}/blob/{ref}/"


def checkout(ref: str | None, offline: bool) -> tuple[str, str]:
    """Shallow-fetch mapreader-examples at `ref` into the cache; return (commit sha, commit date).

    Uses git rather than the GitHub API, so builds don't run into API rate limits.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(CLONE), *args], check=True, capture_output=True, text=True).stdout.strip()

    if not offline:
        if not (CLONE / ".git").exists():
            CLONE.mkdir(parents=True, exist_ok=True)
            git("init", "-q")
            git("remote", "add", "origin", f"https://github.com/{REPO}.git")
        git("fetch", "-q", "--depth", "1", "origin", ref or BRANCH)
        git("checkout", "-q", "--force", "FETCH_HEAD")
    elif not (CLONE / ".git").exists():
        raise SystemExit("no cached copy of mapreader-examples; run once without --offline")
    return git("rev-parse", "HEAD"), git("log", "-1", "--format=%cs")


def run_links(path: str) -> dict[str, str]:
    return {
        "colab": f"https://colab.research.google.com/github/{REPO}/blob/{REF}/{path}",
        "binder": f"https://mybinder.org/v2/gh/{REPO}/{REF}?labpath={path}",
        "github": BLOB + path,
        "download": RAW + path,
    }


def load_examples() -> list[dict]:
    try:
        import yaml  # type: ignore
    except ImportError:
        sys.exit("needs PyYAML: uv run --with pyyaml python scripts/gen_notebooks.py")
    return yaml.safe_load((SITE / "src" / "data" / "examples.yaml").read_text())


def read_notebook(path: str) -> dict:
    return json.loads((CLONE / path).read_text(encoding="utf-8"))


def src(cell: dict) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def fence(text: str, lang: str = "") -> str:
    # pick a fence longer than any backtick run inside
    ticks = "`" * max(3, max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


DOCS = SITE / "src" / "content" / "docs"
RTD = re.compile(r"https://mapreader\.readthedocs\.io/en/latest/([\w/.-]+?)(?:\.html|/)?(#[\w-]+)?$")
# old pages merged away in the new docs
RTD_ALIASES = {"using-mapreader/step-by-step-guide/4-classify": "using-mapreader/step-by-step-guide/4-classify/train"}


def local_docs(url: str) -> str:
    """An old Read the Docs URL -> the same page in these docs (relative), if it exists here."""
    m = RTD.match(url)
    if not m:
        return url
    slug = m.group(1).removesuffix("/index")
    slug = RTD_ALIASES.get(slug, slug)
    if any((DOCS / f"{slug}{ext}").exists() for ext in (".md", ".mdx", "/index.md", "/index.mdx")):
        return f"../../{slug}/{m.group(2) or ''}"
    return url


def fix_markdown(md: str, nb_dir: str) -> str:
    """Demote headings (the page title is the h1), point relative links at GitHub,
    and send old Read the Docs links to the matching page in these docs."""
    md = re.sub(r"^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", md, flags=re.M)

    def rel(url: str, image: bool) -> str:
        if re.match(r"^(https?:|mailto:|#|data:)", url):
            return local_docs(url)
        return (RAW if image else BLOB) + f"{nb_dir}/{url}".replace("/./", "/")

    md = re.sub(r"(!\[[^\]]*\]\()([^)\s]+)", lambda m: m.group(1) + rel(m.group(2), True), md)
    md = re.sub(r"((?<!!)\[[^\]]*\]\()([^)\s]+)", lambda m: m.group(1) + rel(m.group(2), False), md)
    md = re.sub(r'(<img[^>]*src=")([^"]+)', lambda m: m.group(1) + rel(m.group(2), True), md)
    # a bare guide URL on its own line (the notebooks do this under each heading)
    md = re.sub(
        r"^(https://mapreader\.readthedocs\.io/\S+)\s*$",
        lambda m: f"[Read the guide for this step →]({local_docs(m.group(1))})",
        md,
        flags=re.M,
    )
    return md


def render_outputs(cell: dict, page_id: str) -> list[str]:
    parts: list[str] = []
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream":
            parts.append(fence("".join(out.get("text", "")), "text"))
        elif kind in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "image/png" in data:
                png = base64.b64decode("".join(data["image/png"]))
                name = hashlib.sha1(png).hexdigest()[:12] + ".png"
                IMG_OUT.joinpath(page_id).mkdir(parents=True, exist_ok=True)
                IMG_OUT.joinpath(page_id, name).write_bytes(png)
                parts.append(f'<img class="nb-output-img" src="../../notebook-outputs/{page_id}/{name}" alt="Notebook output" />')
            elif "text/plain" in data:
                parts.append(fence("".join(data["text/plain"]), "text"))
        elif kind == "error":
            parts.append(fence("\n".join(re.sub(r"\x1b\[[0-9;]*m", "", l) for l in out.get("traceback", [])), "text"))
    return [f'<div class="nb-output">\n\n{p}\n\n</div>' for p in parts]


LEVELS = {"beginner": "Beginner", "intermediate": "Intermediate", "advanced": "Advanced"}


def facts(ex: dict, commit_date: str) -> str:
    """The Programming Historian-style header: level, GPU, run time, version, credit, citation."""
    rows = []
    if ex.get("level"):
        rows.append(("Level", LEVELS.get(ex["level"], ex["level"])))
    rows.append(("GPU", "Recommended" if ex.get("gpu") else "Not needed"))
    if ex.get("runtime"):
        rows.append(("Run time", html.escape(ex["runtime"])))
    rows.append(
        (
            "Version",
            f'<a href="https://github.com/{REPO}/tree/{REF}">mapreader-examples@{REF[:7]}</a> ({commit_date})'
            + (f", tested with MapReader {html.escape(ex['tested_with'])}" if ex.get("tested_with") else ""),
        )
    )
    if ex.get("data_credit"):
        rows.append(("Data", html.escape(ex["data_credit"])))
    rows.append(("Cite", '<a href="../../about/cite/">How to cite MapReader</a>'))
    return "\n".join(f"    <div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rows)


def render(ex: dict, nb: dict, commit_date: str) -> tuple[str, int, int]:
    path = ex["notebook"]
    nb_dir = path.rsplit("/", 1)[0]
    links = run_links(path)
    cells = nb.get("cells", [])
    n_code = sum(c["cell_type"] == "code" for c in cells)
    n_out = sum(bool(c.get("outputs")) for c in cells if c["cell_type"] == "code")

    body: list[str] = []
    for c in cells:
        if c["cell_type"] == "markdown":
            body.append(fix_markdown(src(c), nb_dir))
        elif c["cell_type"] == "code" and src(c).strip():
            body.append(fence(src(c), "python"))
            body.extend(render_outputs(c, ex["id"]))

    # notebooks usually start with their own title: drop it, the page has one
    if body and re.match(r"^## ", body[0]) and body[0].count("\n") == 0:
        body = body[1:]

    colab_setup = "\n".join(
        [
            "!git clone https://github.com/maps-as-data/mapreader-examples.git",
            f"!git -C mapreader-examples checkout -q {REF[:12]}",
            f"%cd mapreader-examples/{nb_dir}",
            "!pip install -q -r /content/mapreader-examples/requirements.txt",
        ]
    )
    variants = "".join(
        f' Also available: <a href="{BLOB + v["notebook"]}">{html.escape(v["label"])} version</a>.'
        for v in ex.get("variants", [])
    )
    outputs_note = (
        "This page shows the notebook's code and text. Its outputs (maps, plots, tables) are not saved in the repository, so you will see them when you run it."
        if n_out == 0
        else f"Outputs are shown as they were saved in the notebook ({n_out} of {n_code} code cells)."
    )
    gpu = ex.get("gpu")

    head = f"""---
title: {json.dumps(ex["title"])}
description: {json.dumps(ex["summary"])}
template: splash
---

<!-- Generated by scripts/gen_notebooks.py from {BLOB + path}. Do not edit by hand. -->

<a class="back-link" href="../">← All examples</a>

<div class="nb-run not-content">
  <p class="nb-summary">{html.escape(ex["summary"])}</p>
  <dl class="nb-facts">
{facts(ex, commit_date)}
  </dl>
  <div class="nb-actions">
    <a class="nb-btn primary" href="{links["colab"]}">Open in Colab</a>
    <a class="nb-btn" href="{links["binder"]}">Launch on Binder</a>
    <a class="nb-btn" href="{links["github"]}">View on GitHub</a>
    <a class="nb-btn" href="{links["download"]}" download>Download .ipynb</a>
  </div>
  <p class="nb-note">{outputs_note}{variants}</p>
</div>

<details class="nb-how">
<summary>How to run this notebook</summary>

**In Google Colab** (free, with a GPU; needs a Google account). Colab opens the notebook on its own, without the
example data next to it, so add this as the first cell and run it:

{fence(colab_setup, "python")}
{"" if not gpu else chr(10) + "Choose *Runtime → Change runtime type → GPU* before running: " + html.escape(gpu) + chr(10)}
**On Binder** (free, no account, CPU only and limited memory). Binder builds the whole examples repository,
which takes a few minutes the first time. Good for reading along and running the light steps; training is slow.

**On your own machine.** Clone the examples and follow the [setup in their README]({BLOB}README.md#local-install)
(it installs MapReader with the extra dependencies the examples need), then:

{fence(f"git clone https://github.com/maps-as-data/mapreader-examples.git{chr(10)}cd mapreader-examples{chr(10)}git checkout {REF[:12]}   # the version shown on this page{chr(10)}cd {nb_dir}{chr(10)}jupyter notebook {path.rsplit('/', 1)[1]}", "bash")}

</details>

"""
    return head + "\n\n".join(body) + "\n", n_code, n_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument(
        "--ref",
        default=os.environ.get("MAPREADER_EXAMPLES_REF") or None,
        help="tag, branch or commit of mapreader-examples (default: latest main)",
    )
    args = ap.parse_args()
    sha, date = checkout(args.ref, args.offline)
    set_ref(sha)
    print(f"mapreader-examples @ {sha[:7]} ({date})")

    written = []
    for ex in load_examples():
        if not ex.get("notebook"):
            continue
        nb = read_notebook(ex["notebook"])
        page, n_code, n_out = render(ex, nb, date)
        (OUT / f"{ex['id']}.md").write_text(page, encoding="utf-8")
        written.append(f"{ex['id']} ({n_code} code cells, {n_out} with outputs)")
    print(f"rendered {len(written)} notebooks:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
