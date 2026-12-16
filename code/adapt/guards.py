"""Leakage guards.

Two independent guards, both required by the WorkGym protocol:

1. `WorkspaceReadGuard` — a *runtime* guard. Every path the pipeline resolves on
   the host must live under the declared workspace root; anything else raises.
   Every accepted read is appended to a read log that goes into PROVENANCE.md,
   so a reviewer can see the complete set of bytes the pipeline was exposed to.

2. `scan_vocabulary()` — a *static* guard. The pipeline's own source and prompt
   templates must not mention the evaluation domain. The pipeline is supposed to
   *discover* what the workspace is about; if a domain word is already written
   into a prompt, the discovery is no longer an experiment. The banned list is
   supplied by the caller (see `scripts/adapt/check_generic_vocabulary.py`) so
   this module itself stays domain-free.

Neither guard can see inside a trial container: the adapter is what talks to the
trial, and the workspace is the only thing mounted there. The guards exist for
the *host* side, which is where a careless `open()` of an official task file
would happen.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


class LeakageError(RuntimeError):
    """A pipeline component tried to read outside the workspace root."""


@dataclass
class WorkspaceReadGuard:
    """Refuses host reads outside `workspace_root`; logs the ones it allows.

    The guard resolves symlinks before comparing, so a symlink planted inside
    the workspace cannot be used to walk out of it.
    """

    workspace_root: Path
    reads: list[dict] = field(default_factory=list)
    #: extra roots the *harness* (not the pipeline) may read, e.g. the artifact
    #: directory the pipeline itself wrote. Never contains benchmark paths.
    extra_roots: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        self.extra_roots = [Path(p).resolve() for p in self.extra_roots]

    def _roots(self) -> list[Path]:
        return [self.workspace_root, *self.extra_roots]

    def check(self, path: str | os.PathLike) -> Path:
        resolved = Path(path).resolve()
        for root in self._roots():
            if resolved == root or root in resolved.parents:
                return resolved
        raise LeakageError(
            f"refusing to read {resolved}: outside the workspace root "
            f"{self.workspace_root} (allowed extra roots: {self.extra_roots})"
        )

    def read_text(self, path: str | os.PathLike, *, reason: str = "") -> str:
        resolved = self.check(path)
        data = resolved.read_text(encoding="utf-8", errors="replace")
        self.record(resolved, len(data), reason=reason)
        return data

    def read_bytes(self, path: str | os.PathLike, *, reason: str = "") -> bytes:
        resolved = self.check(path)
        data = resolved.read_bytes()
        self.record(resolved, len(data), reason=reason)
        return data

    def record(self, path: str | os.PathLike, size: int = -1, *, reason: str = "") -> None:
        """Log a read that happened somewhere else (e.g. inside a trial)."""
        self.reads.append(
            {
                "path": str(path),
                "bytes": size,
                "reason": reason,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        )

    def dump(self, path: str | os.PathLike) -> None:
        Path(path).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in self.reads) + "\n",
            encoding="utf-8",
        )


# --------------------------------------------------------------------------
# static vocabulary scan
# --------------------------------------------------------------------------

@dataclass
class VocabularyHit:
    path: str
    line_no: int
    term: str
    line: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line_no}: banned term {self.term!r}: {self.line.strip()[:160]}"


def scan_vocabulary(
    roots: Sequence[str | os.PathLike],
    banned_terms: Iterable[str],
    *,
    suffixes: Sequence[str] = (".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml"),
    exempt: Sequence[str] = (),
) -> list[VocabularyHit]:
    """Grep `roots` for `banned_terms`, word-boundary, case-insensitive.

    `exempt` holds path *substrings* that are allowed to mention a term — used
    for the single per-environment adapter module, which by construction has to
    name its own environment. Nothing else is exempt.

    The scan deliberately ignores a line ending in the marker
    `# noqa: vocab` so that a guard's own banned-word *list* (which must spell
    the words out) does not fail the guard.
    """
    patterns = [(t, re.compile(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", re.I)) for t in banned_terms]
    hits: list[VocabularyHit] = []
    for root in roots:
        root_path = Path(root)
        files = [root_path] if root_path.is_file() else sorted(
            p for p in root_path.rglob("*") if p.is_file() and p.suffix in suffixes
        )
        for f in files:
            spath = str(f)
            if any(e in spath for e in exempt):
                continue
            if "__pycache__" in spath:
                continue
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if line.rstrip().endswith("# noqa: vocab"):
                    continue
                for term, pat in patterns:
                    if pat.search(line):
                        hits.append(VocabularyHit(spath, i, term, line))
    return hits
