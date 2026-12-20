# MapReader documentation

The MapReader documentation site, built with [Astro](https://astro.build/) and
[Starlight](https://starlight.astro.build/) and hosted on Read the Docs at
<https://mapreader.readthedocs.io/>.

How to contribute to the docs, for everyone:
[How to add to or update the MapReader documentation](src/content/docs/community-and-contributions/contribution-guide/getting-started-with-contributions/add-or-update-documentation.md).
This file is for maintainers.

## Run it locally

Needs Node ≥ 22.23 and Python ≥ 3.9.

```bash
cd docs
npm ci
python3 -m pip install -r requirements.txt   # Griffe and PyYAML, for the generators
npm run generate                               # API reference, changelog, example notebooks
npm run dev                                    # http://localhost:4321/
```

`npm run build && npm run check-links` does what Read the Docs does: it builds into `dist/` and
fails on any broken internal link or `#anchor`.

## What is written, what is generated

| Path | What |
|---|---|
| `src/content/docs/` | The pages, in Markdown (`.md`) or MDX (`.mdx`, for pages with components) |
| `src/data/nav-topics.mjs` | The five header topics and each topic's sidebar |
| `src/data/examples.yaml` | The examples on the Examples page, and which notebooks to render |
| `src/data/pipeline-stages.yaml` | The pipeline steps, shared by the diagrams and the Examples filter |
| `src/components/` | Page components (pipeline diagram, map viewer, examples explorer) and Starlight overrides (`overrides/`) |
| `src/scripts/versions.ts` | The version picker, filled from Read the Docs |
| `scripts/gen_api.py` → `src/content/docs/api/` | API reference from the docstrings in `../mapreader`, read with [Griffe](https://mkdocstrings.github.io/griffe/) without importing anything |
| `scripts/gen_changelog.py` → `src/content/docs/reference/changelog.md` | The changelog page, from `../CHANGELOG.md` |
| `scripts/gen_notebooks.py` → `src/content/docs/examples/<id>.md` | The notebooks in `examples.yaml`, from a shallow clone of [mapreader-examples](https://github.com/maps-as-data/mapreader-examples), with Colab / Binder / GitHub links pinned to that commit |
| `scripts/check_links.py` | Internal link check, run after every build |
| `scripts/make_demo_data.py` | Writes the **made-up** predictions used by the map demo (to be replaced by real output) |

Generated files are gitignored. Don't edit them: edit the docstrings, `CHANGELOG.md` or the notebooks.

## Versions on Read the Docs

`../.readthedocs.yaml` builds this site for every version and pull request. Read the Docs serves
each under its own path (`/en/latest/`, `/en/v1.9.0/`, …) and sets `READTHEDOCS_CANONICAL_URL`,
which `astro.config.mjs` uses as the site's base path. Each version is built from its own commit,
so older versions keep the docs they were released with. Releases before this site (v1.8.3 and
earlier) still build with Sphinx from their own tags.

The version picker in the lower-left corner reads the list of versions from Read the Docs
Addons (`readthedocs-addons-data-ready`), so it only appears on Read the Docs.

### One-off settings in the Read the Docs dashboard

- **Addons → Flyout menu:** turn off; the site has its own version picker.
- **Addons → Notifications:** keep "non-latest version" and "pull request" notifications on.
- **Addons → Search:** turn off, so the site's own search (Pagefind) handles <kbd>/</kbd> and <kbd>Ctrl K</kbd>.
- **Settings → Pull request builds:** turn on, for a preview link on every pull request.
- **Redirects:** add the rules below. Read the Docs only redirects when a page is missing, so the
  old Sphinx versions, whose pages still exist, are not affected.

### Redirects from the Sphinx site

One **"HTML to clean URL"** rule sends every `/page.html` to `/page/`. Then these **page
redirects** catch the pages that were merged or moved:

| From | To |
|---|---|
| `/introduction-to-mapreader/what-is-mapreader/` | `/introduction/what-is-mapreader/` |
| `/introduction-to-mapreader/` | `/introduction/what-is-mapreader/` |
| `/introduction-to-mapreader/why-should-you-use-mapreader/` | `/` |
| `/introduction-to-mapreader/who-might-be-interested-in-mapreader/` | `/` |
| `/introduction-to-mapreader/what-skills-do-i-need-to-use-mapreader/` | `/` |
| `/introduction-to-mapreader/project-curriculum-vitae/` | `/about/research-using-mapreader/` |
| `/getting-started/` | `/getting-started/quickstart/` |
| `/getting-started/installation-instructions/` | `/getting-started/installation-instructions/1-set-up-virtual-environment/` |
| `/using-mapreader/` | `/introduction/what-is-mapreader/` |
| `/using-mapreader/input-guidance/` | `/using-mapreader/input-guidance/file-map-options/` |
| `/using-mapreader/step-by-step-guide/` | `/using-mapreader/step-by-step-guide/1-download/` |
| `/using-mapreader/step-by-step-guide/4-classify/` | `/using-mapreader/step-by-step-guide/4-classify/train/` |
| `/in-depth-resources/` | `/in-depth-resources/coding-basics/terminal/` |
| `/in-depth-resources/coding-basics/` | `/in-depth-resources/coding-basics/terminal/` |
| `/in-depth-resources/worked-examples/*` | `/examples/` |
| `/in-depth-resources/api/*` | `/api/mapreader/` |
| `/community-and-contributions/` | `/community-and-contributions/joining-the-community/` |
| `/community-and-contributions/contribution-guide/` | `/community-and-contributions/contribution-guide/ways-of-working/` |
| `/community-and-contributions/contribution-guide/getting-started-with-contributions/` | `/community-and-contributions/contribution-guide/ways-of-working/` |
| `/community-and-contributions/contribution-guide/developers-corner/` | `/community-and-contributions/contribution-guide/developers-corner/running-tests/` |

Pages inside the contribution-guide sections kept their addresses. The `*` rows are wildcard
page redirects.
