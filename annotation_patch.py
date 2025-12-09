"""
Utilities to describe, validate, and apply compact annotation patches.

The annotator model is expected to emit a small JSON array of edit
instructions instead of regenerating the full Dafny program. Each edit
specifies a 1-based line number in the original source and whether to
insert annotation text before or after that line. This keeps generations
short and makes reward computation faster because we reconstitute the
annotated code locally.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

from pydantic import BaseModel, RootModel

class DafnyAnnotation(BaseModel):
    line: int
    content: str

    def normalized(self) -> "DafnyAnnotation":
        """Return a copy with trimmed content and validated fields."""
        if self.line <= 0:
            raise ValueError("line must be >= 1")
        cleaned = self.content.rstrip("\n")
        if not cleaned.strip():
            raise ValueError("content must be non-empty")
        return DafnyAnnotation(
            line=self.line,
            content=cleaned,
        )

class DafnyAnnotationList(RootModel[List[DafnyAnnotation]]):
    pass


def apply_edits(source: str, edits: Sequence[DafnyAnnotation]) -> str:
    """
    Apply a sequence of edits to the original Dafny source.

    Insertions are applied in reverse line order to keep downstream indices
    stable. Multi-line content is split and inserted line-by-line.
    """
    if not edits:
        return source

    lines = source.splitlines()
    trailing_newline = source.endswith("\n")

    # Sort descending by line number so earlier insertions do not shift later anchors.
    ordered = sorted(
        (e.normalized() for e in edits), key=lambda e: e.line, reverse=True
    )

    for edit in ordered:
        anchor_idx = max(0, edit.line - 1)
        insert_at = anchor_idx
        insert_at = min(insert_at, len(lines))

        lines.insert(insert_at, edit.content)

    updated = "\n".join(lines)
    if trailing_newline:
        updated += "\n"
    return updated


def summarise_edits(edits: Iterable[DafnyAnnotation]) -> str:
    """
    Human-readable summary string for logging.
    """
    parts = [f"{edit.line}" for edit in edits]
    return ", ".join(parts)
