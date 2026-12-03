"""Split a markdown document into heading-based chunks (spec §7).

Each heading starts a new section, so a chunk never spans two sections. A
section longer than `max_tokens` is cut into windows that overlap by about
`overlap_tokens`, and each later window repeats the section's heading so it
still says what it is about.

Tokens are estimated (words and punctuation marks), which tracks LLM token
counts closely enough for sizing chunks without a tokenizer dependency.
"""

import re
from dataclasses import dataclass

MAX_TOKENS = 800
OVERLAP_TOKENS = 100

_HEADING = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
_TOKEN = re.compile(r"\w+|[^\w\s]")
_UNIT = re.compile(r"\S+\s*")


def count_tokens(text: str) -> int:
    """Estimated tokens: each word and each punctuation mark counts as one."""
    return len(_TOKEN.findall(text))


@dataclass(frozen=True)
class Section:
    heading: str  # the heading line, e.g. "## Entitlement"; "" for text before any heading
    text: str  # the heading line plus its body


def split_sections(markdown: str) -> list[Section]:
    """Sections at every heading. A heading with no body is folded into the next section."""
    starts = [match.start() for match in _HEADING.finditer(markdown)]
    if not starts or starts[0] > 0:
        starts.insert(0, 0)
    bounds = zip(starts, [*starts[1:], len(markdown)], strict=True)
    raw = [markdown[start:end].strip() for start, end in bounds]

    sections: list[Section] = []
    carried = ""  # headings with nothing under them yet, e.g. the document title
    for text in raw:
        if not text:
            continue
        first, _, body = text.partition("\n")
        heading = first if _HEADING.match(first) else ""
        if heading and not body.strip():
            carried = f"{carried}\n\n{text}".strip()
            continue
        sections.append(Section(heading=heading, text=f"{carried}\n\n{text}".strip()))
        carried = ""
    if carried:
        sections.append(Section(heading=carried.splitlines()[-1], text=carried))
    return sections


def _windows(units: list[str], budget: int, overlap: int) -> list[list[str]]:
    """Greedy windows of whole units, each within `budget`, overlapping by ~`overlap` tokens."""
    costs = [count_tokens(unit) for unit in units]
    windows: list[list[str]] = []
    start = 0
    while start < len(units):
        end, used = start, 0
        while end < len(units) and (used + costs[end] <= budget or end == start):
            used += costs[end]
            end += 1
        windows.append(units[start:end])
        if end == len(units):
            break
        # Step back from `end` until about `overlap` tokens are repeated.
        back, repeated = end, 0
        while back > start + 1 and repeated + costs[back - 1] <= overlap:
            back -= 1
            repeated += costs[back]
        start = back
    return windows


def chunk_section(
    section: Section, max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
) -> list[str]:
    """The section as one chunk, or as overlapping windows if it is too long."""
    if count_tokens(section.text) <= max_tokens:
        return [section.text]
    # Every window after the first starts with the heading, so leave room for it in all.
    prefix = f"{section.heading}\n\n" if section.heading else ""
    budget = max_tokens - count_tokens(prefix)
    if budget <= overlap_tokens:
        raise ValueError("max_tokens leaves no room after the heading and overlap")
    units = _UNIT.findall(section.text)
    windows = ["".join(window).strip() for window in _windows(units, budget, overlap_tokens)]
    return [windows[0], *(prefix + window for window in windows[1:])]


def chunk_markdown(
    markdown: str, max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
) -> list[str]:
    """All chunks of a document body, in order."""
    return [
        chunk
        for section in split_sections(markdown)
        for chunk in chunk_section(section, max_tokens, overlap_tokens)
    ]
