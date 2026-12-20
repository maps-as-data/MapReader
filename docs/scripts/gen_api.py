"""Generate Markdown API reference pages for Starlight from MapReader's docstrings.

Uses Griffe (the parser behind mkdocstrings) to read the source *statically*:
nothing is imported, so torch & friends don't need to be installed.

    uv run --with griffe python scripts/gen_api.py                 # current working tree
    uv run --with griffe python scripts/gen_api.py --ref v1.7.0    # a git tag (for frozen snapshots)

Writes one page per module into src/content/docs/api/ (wiped first).
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import griffe

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
OUT = SITE / "src" / "content" / "docs" / "api"

SKIP_MODULES = {"mapreader._version", "mapreader.__main__"}


# ---------------------------------------------------------------- text helpers
def rst_to_md(text: str) -> str:
    """Convert the bits of reStructuredText that appear in MapReader docstrings."""
    if not text:
        return ""
    text = re.sub(r":(?:py:)?(?:class|func|meth|attr|mod|obj|data|exc):`~?([^`]+)`", r"`\1`", text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r"`([^`<]+?)\s*<([^>]+)>`_", r"[\1](\2)", text)  # `label <url>`_
    # ".. note::" style directives -> blockquote
    text = re.sub(r"^\.\. (\w+)::\s*(.*)$", lambda m: f"> **{m.group(1).title()}:** {m.group(2)}", text, flags=re.M)
    return text.strip()


def cell(text: str) -> str:
    """Make text safe inside a GFM table cell: `|` splits cells even inside code spans."""
    return text.replace("\n", " ").replace("|", "\\|")


def code_cell(value) -> str:
    return f"`{cell(str(value))}`" if value not in (None, "") else ""


def ann(a) -> str:
    return str(a) if a is not None else ""


def signature(fn: griffe.Function, *, drop_self: bool = True) -> str:
    parts = []
    star_done = False
    for p in fn.parameters:
        if drop_self and p.name in ("self", "cls"):
            continue
        kind = p.kind.value if p.kind else ""
        prefix = ""
        if kind == "variadic positional":
            prefix, star_done = "*", True
        elif kind == "variadic keyword":
            prefix = "**"
        elif kind == "keyword-only" and not star_done:
            parts.append("*")
            star_done = True
        s = prefix + p.name
        if p.annotation is not None:
            s += f": {p.annotation}"
        if p.default is not None:
            s += f" = {p.default}"
        parts.append(s)
    ret = f" -> {fn.returns}" if fn.returns is not None else ""
    if sum(len(x) for x in parts) > 60:
        inner = ",\n    ".join(parts)
        return f"({chr(10)}    {inner},{chr(10)}){ret}"
    return f"({', '.join(parts)}){ret}"


def docstring_md(obj, level: int) -> str:
    if not obj.docstring:
        return ""
    out: list[str] = []
    for sec in obj.docstring.parse("numpy"):
        kind = sec.kind.value
        if kind == "text":
            out.append(rst_to_md(sec.value))
        elif kind in ("parameters", "other parameters", "attributes"):
            title = {"parameters": "Parameters", "other parameters": "Other parameters", "attributes": "Attributes"}[kind]
            rows = ["| Name | Type | Description | Default |", "|---|---|---|---|"]
            for p in sec.value:
                desc = cell(rst_to_md(p.description))
                default = getattr(p, "default", None)
                rows.append(
                    f"| `{p.name}` | {code_cell(ann(p.annotation))} "
                    f"| {desc} | {code_cell(default)} |"
                )
            out.append(f"**{title}**\n\n" + "\n".join(rows))
        elif kind in ("returns", "yields", "raises", "warns"):
            items = []
            for r in sec.value:
                name = getattr(r, "name", "") or ""
                t = ann(r.annotation)
                head = " ".join(x for x in [f"`{name}`" if name else "", f"`{t}`" if t else ""] if x)
                items.append(f"- {head}: {rst_to_md(r.description)}".replace("- : ", "- "))
            out.append(f"**{kind.title()}**\n\n" + "\n".join(items))
        elif kind == "examples":
            chunks = []
            for sub_kind, txt in sec.value:
                if sub_kind.value == "examples":
                    chunks.append(f"```python\n{txt}\n```")
                else:
                    chunks.append(rst_to_md(txt))
            out.append("**Examples**\n\n" + "\n\n".join(chunks))
        elif kind == "admonition":
            label = (sec.title or sec.value.annotation or "Note").strip()
            aside = "caution" if label.lower() in ("warning", "warnings", "caution") else "note"
            out.append(f":::{aside}[{label}]\n{rst_to_md(sec.value.description)}\n:::")
    return "\n\n".join(x for x in out if x)


def public(members):
    # filter aliases (imports) *before* touching attributes that would resolve them
    own = [(n, m) for n, m in members.items() if not m.is_alias]
    for name, m in sorted(own, key=lambda kv: kv[1].lineno or 0):
        if name.startswith("_") and name != "__init__":
            continue
        yield name, m


def render_function(fn, heading: str, h: int, *, method: bool) -> str:
    lines = [f"{'#' * h} {heading}", "", f"```python\n{fn.name}{signature(fn, drop_self=method)}\n```", ""]
    doc = docstring_md(fn, h)
    if doc:
        lines += [doc, ""]
    return "\n".join(lines)


def render_class(cls: griffe.Class, h: int) -> str:
    init = cls.members.get("__init__")
    sig = signature(init) if isinstance(init, griffe.Function) else "()"
    bases = ", ".join(str(b) for b in cls.bases)
    lines = [f"{'#' * h} {cls.name}", ""]
    if bases:
        lines += [f"<small>Bases: `{bases}`</small>", ""]
    lines += [f"```python\nclass {cls.name}{sig}\n```", ""]
    doc = docstring_md(cls, h) or (docstring_md(init, h) if isinstance(init, griffe.Function) else "")
    if doc:
        lines += [doc, ""]
    for name, m in public(cls.members):
        if name == "__init__":
            continue
        if isinstance(m, griffe.Function):
            lines.append(render_function(m, f"{cls.name}.{name}", h + 1, method=True))
    return "\n".join(lines)


def render_module(mod: griffe.Module, version: str | None) -> str | None:
    is_root = "." not in mod.path
    classes = [m for _, m in public(mod.members) if isinstance(m, griffe.Class)]
    funcs = [m for _, m in public(mod.members) if isinstance(m, griffe.Function)]
    if not classes and not funcs:
        return None
    desc = (mod.docstring.value.splitlines()[0] if mod.docstring else f"API reference for {mod.path}").replace('"', "'")
    body = [
        "---",
        f'title: "{mod.path}"',
        f'description: "{desc}"',
        "sidebar:",
        f'  label: "{mod.path.split(".")[-1]}"',  # the sidebar group already names the subpackage
        *(["  order: 0"] if is_root else []),
        "---",
        "",
        "<!-- Generated by scripts/gen_api.py with Griffe. Do not edit by hand. -->",
        "",
    ]
    if is_root:
        # the package page is the first page of the API reference: give it the lead
        body += [
            "Every public class and function in MapReader, generated from the docstrings in the code "
            "with [Griffe](https://mkdocstrings.github.io/griffe/), so it always matches the version you are reading. "
            "Use the menu to browse by subpackage, or search for a name.",
            "",
            "Most projects start with [`load.images`](../load/images/) (`MapImages`), then use "
            "[`annotate`](../annotate/annotator/), [`classify`](../classify/classifier/) and "
            "[`spot_text`](../spot_text/runner_base/).",
            "",
        ]
    if mod.docstring:
        body += [rst_to_md(mod.docstring.value), ""]
    if version:
        body += [f"Source: `mapreader` at `{version}`.", ""]
    for c in classes:
        body.append(render_class(c, 2))
    for f in funcs:
        body.append(render_function(f, f.name, 2, method=False))
    return "\n".join(body)


def walk(mod: griffe.Module):
    yield mod
    # walk real submodules only; `from .process import x` inside mapreader/process
    # creates an alias that would otherwise loop back on itself
    subs = [m for m in mod.members.values() if not m.is_alias and m.is_module]
    for sub in sorted(subs, key=lambda m: m.path):
        yield from walk(sub)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", help="git ref (tag/branch) to document instead of the working tree")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.ref:
        pkg = griffe.load_git("mapreader", ref=args.ref, repo=REPO, docstring_parser="numpy")
    else:
        pkg = griffe.load("mapreader", search_paths=[REPO], docstring_parser="numpy", allow_inspection=False)

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    written = []
    for mod in walk(pkg):
        if mod.path in SKIP_MODULES:
            continue
        md = render_module(mod, args.ref)
        if md is None:
            continue
        rel = Path(*mod.path.split(".")[1:]) if "." in mod.path else Path("mapreader")
        target = args.out / rel.with_suffix(".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(md, encoding="utf-8")
        written.append(mod.path)

    print(f"wrote {len(written)} module pages to {args.out}")


if __name__ == "__main__":
    main()
