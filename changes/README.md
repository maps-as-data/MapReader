# Changelog fragments

Each pull request that changes MapReader adds one small file to this folder instead of editing `CHANGELOG.md`.
Because every pull request adds its own file, pull requests no longer conflict with each other over the changelog.
When a new version is released, the files are collected into `CHANGELOG.md` and removed from this folder.

## Adding a fragment

1. Open your pull request so that it has a number.
2. Add a file named `<pull request number>.<type>.md`, for example `612.fixed.md`.
   `<type>` is one of:
   - `changed`: a change to existing behaviour
   - `added`: a new feature
   - `removed`: a feature that was removed
   - `fixed`: a bug fix
3. Write one line describing the change, in the style of [Common Changelog](https://common-changelog.org/), for example:

   ```markdown
   Fix the `model_summary` method in the `ClassifierContainer` class
   ```

   Do not add a link to the pull request: it is added for you.

If a pull request makes more than one kind of change, add one file for each (`612.fixed.md` and `612.added.md`).
To add two entries of the same type, number them: `612.added.md` and `612.added.1.md`.

To see how the next release's changelog will look, run:

```bash
uvx towncrier build --draft --version next
```

Minor changes that users won't notice (docstrings, formatting, tests, CI) don't need a fragment.
Add the `no changelog` label to the pull request instead.

## Releasing

Before tagging a release, collect the fragments into `CHANGELOG.md`, then commit the result:

```bash
uvx towncrier build --version vX.Y.Z
```
