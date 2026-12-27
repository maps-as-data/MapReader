from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import pathlib
from importlib import metadata


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _version(package: str) -> str | None:
    # Read the installed version without importing the package (importing
    # mapreader loads torch).
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def fingerprint(path: str | pathlib.Path) -> str | None:
    """Return a short fingerprint of a file or folder, or None if it is missing.

    A file is hashed by its contents. A folder is hashed by the names, sizes and
    modification times of the files in it, since hashing tens of thousands of
    patches on every ``status`` would be slow.

    Parameters
    ----------
    path : str or pathlib.Path
        The file or folder.

    Returns
    -------
    str or None
        A hex digest, or None if ``path`` does not exist.
    """
    path = pathlib.Path(path)
    h = hashlib.sha256()
    if path.is_file():
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    elif path.is_dir():
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            stat = file.stat()
            h.update(
                f"{file.relative_to(path).as_posix()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
            )
    else:
        return None
    return h.hexdigest()[:16]


class Run:
    """One step being run, collecting what it read and wrote.

    Made by :meth:`RunLog.record`; not meant to be created directly.
    """

    def __init__(self, step: str, args: dict, root: pathlib.Path):
        self.root = root
        self.entry = {
            "step": step,
            "args": args,
            "started": _now(),
            "finished": None,
            "status": "running",
            "inputs": {},
            "outputs": [],
            "versions": {
                "mapreader": _version("mapreader"),
            },
        }

    def _rel(self, path: str | pathlib.Path) -> str:
        path = pathlib.Path(path)
        if not path.is_absolute():
            path = self.root / path
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def add_input(self, path: str | pathlib.Path) -> None:
        """Note a file or folder the step read, with its current fingerprint."""
        rel = self._rel(path)
        self.entry["inputs"][rel] = fingerprint(self.root / rel)

    def add_output(self, path: str | pathlib.Path) -> None:
        """Note a file or folder the step wrote."""
        rel = self._rel(path)
        if rel not in self.entry["outputs"]:
            self.entry["outputs"].append(rel)


class RunLog:
    """The project's run log, ``runs/log.jsonl``: one JSON object per run.

    Parameters
    ----------
    path : str or pathlib.Path
        The log file.
    root : str or pathlib.Path
        The project folder, which paths in the log are relative to.
    """

    def __init__(self, path: str | pathlib.Path, root: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self.root = pathlib.Path(root).resolve()

    def entries(self) -> list[dict]:
        """Return every run in the log, oldest first.

        Lines that cannot be read (for example, one cut short by a crash) are skipped.
        """
        if not self.path.is_file():
            return []
        entries = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[WARNING] Skipping an unreadable line in {self.path}.")
        return entries

    def last(self, step: str, status: str | None = "ok") -> tuple[int, dict] | None:
        """Return the latest run of ``step`` and its position in the log.

        Parameters
        ----------
        step : str
            The step's name, e.g. "patchify".
        status : str or None, optional
            Only consider runs with this status, by default "ok". None for any.

        Returns
        -------
        tuple of (int, dict) or None
            The run's position in the log and its entry, or None if it never ran.
        """
        found = None
        for i, entry in enumerate(self.entries()):
            if entry.get("step") == step and (
                status is None or entry.get("status") == status
            ):
                found = (i, entry)
        return found

    def append(self, entry: dict) -> None:
        """Add a finished run to the log."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @contextlib.contextmanager
    def record(self, step: str, args: dict | None = None):
        """Record a run of ``step`` in the log, whether it succeeds or fails.

        Parameters
        ----------
        step : str
            The step's name, e.g. "patchify".
        args : dict or None, optional
            The settings the step ran with, by default None.

        Yields
        ------
        Run
            Call ``add_input`` and ``add_output`` on it while the step runs.

        Examples
        --------
        >>> with project.log.record("patchify", {"size": 100}) as run:
        ...     run.add_input("maps")
        ...     ...
        ...     run.add_output("patches")
        """
        run = Run(step, args or {}, self.root)
        try:
            yield run
        except BaseException as err:
            run.entry["status"] = "failed"
            run.entry["error"] = f"{type(err).__name__}: {err}"
            raise
        else:
            run.entry["status"] = "ok"
        finally:
            run.entry["finished"] = _now()
            self.append(run.entry)
