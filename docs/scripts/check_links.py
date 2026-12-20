"""Check every internal link and #anchor in the built site; exit 1 if any is broken.

    python3 scripts/check_links.py dist

Run after `astro build`. External links are not checked (they would make builds flaky).
The site's base path comes from READTHEDOCS_CANONICAL_URL, as in astro.config.mjs.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

HREF = re.compile(r'<a\s[^>]*?href="([^"]+)"')
ID = re.compile(r'\sid="([^"]+)"')


def main() -> int:
    dist = Path(sys.argv[1] if len(sys.argv) > 1 else "dist").resolve()
    base = urlparse(os.environ.get("READTHEDOCS_CANONICAL_URL", "http://localhost/")).path
    ids: dict[Path, set[str]] = {}
    broken: list[tuple[str, str]] = []
    checked = 0

    def target(path: str) -> Path | None:
        if not path.startswith(base):
            return None
        rel = path[len(base):]
        f = dist / rel
        return f / "index.html" if path.endswith("/") or f.is_dir() else f

    for page in sorted(dist.rglob("*.html")):
        rel_dir = page.parent.relative_to(dist).as_posix()
        here = base + (rel_dir + "/" if rel_dir != "." else "")
        for href in HREF.findall(page.read_text(encoding="utf-8")):
            if re.match(r"^(https?:|mailto:|javascript:|data:|//)", href):
                continue
            checked += 1
            url = urljoin(here, href)
            path, _, frag = url.partition("#")
            path = unquote(path.split("?")[0])
            where = page.relative_to(dist).as_posix()
            f = target(path) if path else page
            if f is None or not f.exists():
                broken.append((where, href))
                continue
            if frag and f.suffix == ".html":
                if f not in ids:
                    ids[f] = set(ID.findall(f.read_text(encoding="utf-8")))
                if unquote(frag) not in ids[f]:
                    broken.append((where, href))

    if not checked:
        print(f"no links found in {dist}: did the build run?")
        return 1
    print(f"checked {checked} internal links: {len(broken)} broken")
    for where, href in broken:
        print(f"  {where}: {href}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
