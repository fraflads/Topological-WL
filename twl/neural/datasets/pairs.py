"""Enantiomer pairs: a parent (``graph_key``) has two stereoisomers (``stereo_key``); only
complete pairs are kept."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")

#: Members a parent must have to be usable: an enantiomeric pair, no more.
PAIR_SIZE = 2


@dataclass(frozen=True)
class PairReport:
    """What a split looked like before and after enforcing completeness."""

    records_in: int
    records_out: int
    parents_out: int
    orphans: int  # parents seen with fewer than PAIR_SIZE members
    overfull: int  # parents seen with more

    @property
    def dropped_records(self) -> int:
        return self.records_in - self.records_out

    def line(self, tag: str, split: str, unit: str = "records") -> str:
        head = f"[{tag}] {split}: {self.records_out} {unit}, {self.parents_out} pairs"
        if not self.orphans and not self.overfull:
            return head + ", all complete"
        parts = []
        if self.orphans:
            parts.append(f"{self.orphans} incomplete")
        if self.overfull:
            parts.append(f"{self.overfull} OVERFULL")
        return (
            head + f" ({'; '.join(parts)} dropped, "
            f"{self.dropped_records} {unit} removed)"
        )


def group_by_parent(
    records: Iterable[T], parent_of: Callable[[T], str], member_of: Callable[[T], str]
) -> dict[str, set[str]]:
    """Parent key -> the distinct stereoisomers under it (members, not records)."""
    members: dict[str, set[str]] = defaultdict(set)
    for r in records:
        members[parent_of(r)].add(member_of(r))
    return members


def drop_incomplete_parents(
    records: list[T],
    parent_of: Callable[[T], str],
    member_of: Callable[[T], str],
) -> tuple[list[T], PairReport]:
    """Keep only records whose parent carries exactly ``PAIR_SIZE`` members."""
    members = group_by_parent(records, parent_of, member_of)
    keep = {p for p, ms in members.items() if len(ms) == PAIR_SIZE}
    kept = [r for r in records if parent_of(r) in keep]
    return kept, PairReport(
        records_in=len(records),
        records_out=len(kept),
        parents_out=len(keep),
        orphans=sum(1 for ms in members.values() if len(ms) < PAIR_SIZE),
        overfull=sum(1 for ms in members.values() if len(ms) > PAIR_SIZE),
    )
