---
title: "How to add to or update the MapReader documentation"
sidebar:
  order: 2
---

The MapReader documentation is written in Markdown, built with [Astro Starlight](https://starlight.astro.build/) and hosted on [Read the Docs](https://about.readthedocs.com/).
Everything lives in the `docs/` folder of the [MapReader repository](https://github.com/maps-as-data/MapReader).
You can help by:

- making existing pages clearer;
- fixing errors, such as typos or code that no longer works;
- writing new pages, or new worked examples that show MapReader in use.

## Before you begin

Check that there is an issue for your change on the [MapReader repository](https://github.com/maps-as-data/MapReader/issues), or create one.
Assign yourself to it, or comment to say you are working on it.
Then fork the repository to make your changes.

For a small fix to one page you don't need anything installed: use the **Edit page** link at the bottom of the page, which opens it for editing on GitHub.

## Where things are

| To change | Edit |
|---|---|
| A page | `docs/src/content/docs/<section>/<page>.md`; the file's path is the page's address |
| The menus (the header tabs and the sidebars) | `docs/src/data/nav-topics.mjs` |
| The examples on the [Examples](../../../../examples/) page | `docs/src/data/examples.yaml` |
| The [API reference](../../../../api/mapreader/) | The docstrings in the code: the reference is generated from them at every build. See [adding or updating code](../add-or-update-code/). |
| The [changelog](../../../../reference/changelog/) | `CHANGELOG.md` at the top of the repository |

## Writing a page

Each page starts with a short header ("frontmatter") giving its title:

```md
---
title: Load and patchify
description: One sentence for search engines and link previews.
---

The page starts here, without repeating the title.
```

Write in ordinary [Markdown](https://www.markdownguide.org/basic-syntax/), and:

- **Start each sentence on a new line.** It makes no difference to the page, but makes changes much easier to review in a pull request.
- **Link to other pages with relative links** ending in `/`, e.g. `[load your maps](../2-load/)`. The build checks every link and fails if one is broken.
- **Use `##` for the first heading level** on a page: the title is the page's only top-level heading.
- **Use asides** for notes and warnings:

  ```md
  :::note
  Something worth knowing.
  :::

  :::caution
  Something that can go wrong.
  :::
  ```

- **Mark code blocks with their language** (` ```python `, ` ```bash `) so they are highlighted and get a copy button.

A page that needs components, such as the pipeline diagram or a map, is written in MDX (`.mdx`), which is Markdown that can also import and use components.
See Starlight's [authoring guide](https://starlight.astro.build/guides/authoring-content/) for everything else you can do.

When adding to the step-by-step guide, first give a generic example of how to use the code, then a specific one labelled `#EXAMPLE`:

```python
from mapreader import loader

my_files = loader("./path/to/files/*png")
```

```python
#EXAMPLE
my_files = loader("./maps/*.png")
```

## Adding a page to the menu

A new page appears on the site straight away, but not in a menu.
Add it to the right sidebar in `docs/src/data/nav-topics.mjs`, next to the pages it belongs with:

```js
page('Load and patchify', 'using-mapreader/step-by-step-guide/2-load'),
```

## Previewing your changes

You need [Node.js](https://nodejs.org/) 22.23 or newer and Python.
From the `docs/` folder:

```bash
npm ci
python3 -m pip install -r requirements.txt
npm run generate   # the API reference, changelog and example pages
npm run dev
```

and open <http://localhost:4321/>. The page updates as you save.

Before opening a pull request, run the same checks as the real build:

```bash
npm run build
npm run check-links
```

## When you are finished

Open a [pull request](https://github.com/maps-as-data/MapReader/pulls), link it to the issue it addresses, and describe what you changed.
Read the Docs builds a preview of the site for every pull request and links it from the pull request's checks, so you and the reviewers can see the result.
