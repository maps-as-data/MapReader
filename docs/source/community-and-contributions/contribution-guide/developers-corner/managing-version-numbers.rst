Managing version numbers
========================

To assign meaning to the version number, we use `semantic versioning <https://semver.org/>`_.
The version number is taken from git tags by `setuptools-scm <https://setuptools-scm.readthedocs.io/>`_ when the package is built; it is not written anywhere in the source.  To release a new version, tag it:

.. code-block:: bash

  git checkout main
  git tag -a v1.2.3 -m "mapreader-1.2.3"
  git push --tags

Builds from commits after a tag get a development version such as ``1.2.3.post1.dev4`` (four commits after ``v1.2.3``).
Builds need the git history and tags, so CI jobs that build MapReader check out with ``fetch-depth: 0``.
