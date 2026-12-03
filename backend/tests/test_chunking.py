import pytest

from assistant.retrieval.chunking import (
    Section,
    chunk_markdown,
    chunk_section,
    count_tokens,
    split_sections,
)


def paragraph(words: int, start: int = 0) -> str:
    """Numbered words, so overlaps are easy to spot."""
    return " ".join(f"w{n}" for n in range(start, start + words)) + "."


THREE_HEADINGS = """# Leave Policy

## Entitlement

Full-time staff get 25 days.

## Requests

Ask two weeks ahead.

## Carry over

Up to five days.
"""


def test_count_tokens_counts_words_and_punctuation():
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("") == 0
    assert count_tokens("w1 w2 w3.") == 4


def test_three_headings_give_at_least_three_chunks():
    chunks = chunk_markdown(THREE_HEADINGS)

    assert len(chunks) >= 3
    assert [c.splitlines()[-1] for c in chunks] == [
        "Full-time staff get 25 days.",
        "Ask two weeks ahead.",
        "Up to five days.",
    ]


def test_a_heading_with_no_body_joins_the_next_section():
    sections = split_sections(THREE_HEADINGS)

    assert sections[0].text.startswith("# Leave Policy\n\n## Entitlement")
    assert sections[0].heading == "## Entitlement"
    assert all(s.text.count("# Leave Policy") <= 1 for s in sections)


def test_text_before_the_first_heading_is_kept():
    sections = split_sections("Intro text.\n\n## Part\n\nBody.")

    assert [s.text for s in sections] == ["Intro text.", "## Part\n\nBody."]
    assert sections[0].heading == ""


def test_document_without_headings_is_one_section():
    assert split_sections("Just a paragraph.") == [Section(heading="", text="Just a paragraph.")]


def test_trailing_heading_without_body_is_kept():
    sections = split_sections("## A\n\nBody.\n\n## Empty end")

    assert sections[-1].text == "## Empty end"


def test_no_heading_inside_a_code_like_hash_is_split():
    sections = split_sections("## A\n\nUse #hashtag and C# here.")

    assert len(sections) == 1


def test_short_section_is_one_chunk():
    section = Section(heading="## A", text="## A\n\nShort body.")

    assert chunk_section(section) == ["## A\n\nShort body."]


@pytest.mark.parametrize(("max_tokens", "overlap"), [(800, 100), (200, 40), (120, 30)])
def test_no_chunk_goes_over_the_limit(max_tokens, overlap):
    markdown = f"## Long\n\n{paragraph(1500)}\n\n## Short\n\nDone."

    chunks = chunk_markdown(markdown, max_tokens, overlap)

    assert len(chunks) > 2
    assert max(count_tokens(c) for c in chunks) <= max_tokens


def test_consecutive_chunks_of_a_long_section_overlap():
    chunks = chunk_markdown(f"## Long\n\n{paragraph(600)}", max_tokens=200, overlap_tokens=40)

    assert len(chunks) >= 4
    for previous, current in zip(chunks, chunks[1:], strict=False):
        previous_words = set(previous.split())
        repeated = [w for w in current.removeprefix("## Long\n\n").split() if w in previous_words]
        assert repeated, "consecutive chunks should share text"
        assert 10 <= count_tokens(" ".join(repeated)) <= 40


def test_split_chunks_cover_the_whole_section():
    body = paragraph(600)

    chunks = chunk_markdown(f"## Long\n\n{body}", max_tokens=200, overlap_tokens=40)

    seen = {w for c in chunks for w in c.split()}
    assert set(body.split()) <= seen


def test_later_windows_repeat_the_heading_once():
    markdown = f"# Title\n\n## Long\n\n{paragraph(600)}"

    chunks = chunk_markdown(markdown, max_tokens=200, overlap_tokens=40)

    assert chunks[0].startswith("# Title\n\n## Long")
    assert all(c.startswith("## Long\n\n") for c in chunks[1:])
    assert all(c.count("## Long") == 1 for c in chunks)


def test_overlap_too_large_for_the_limit_is_refused():
    with pytest.raises(ValueError):
        chunk_section(Section(heading="## A", text=f"## A\n\n{paragraph(300)}"), 50, 60)
