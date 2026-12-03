"""The docs agree with the repo and the mock (FE-16).

- Every relative link in the project's markdown files points to a file that
  exists and, when it has one, to a heading that exists.
- The mock scenario table in frontend.md §8 matches `mock_client.SCENARIOS`.
- The demo script's prompts trigger the scenarios it names.
- The README's demo users match the mock's.
"""

import re
from pathlib import Path

import pytest

from mock_client import DEMO_USERS, SCENARIOS, select_scenario

ROOT = Path(__file__).resolve().parents[2]

DOCS = [
    "README.md",
    "project-scope.md",
    "demo-script.md",
    "frontend/frontend.md",
    "frontend/tasks.md",
    "backend/backend.md",
    "backend/tasks.md",
]

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]*`")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def prose(path: Path) -> str:
    """The file without code blocks or inline code, where `[x](y)` isn't a link."""
    return INLINE_CODE.sub("", FENCE.sub("", path.read_text(encoding="utf-8")))


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps its text
    text = re.sub(r"[^\w\- ]", "", text.lower())
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    seen: dict[str, int] = {}
    result = set()
    for heading in HEADING.findall(FENCE.sub("", path.read_text(encoding="utf-8"))):
        base = slug(heading.replace("`", ""))
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.add(base if count == 0 else f"{base}-{count}")
    return result


def relative_links() -> list[tuple[str, str]]:
    links = []
    for doc in DOCS:
        for target in LINK.findall(prose(ROOT / doc)):
            if not re.match(r"[a-z][a-z0-9+.-]*:", target):  # skip https:, mailto: ...
                links.append((doc, target))
    return links


def test_every_doc_exists():
    assert [doc for doc in DOCS if not (ROOT / doc).is_file()] == []


def test_the_docs_have_relative_links():
    # Guards the link test below against a regex that silently matches nothing.
    assert len(relative_links()) > 10


@pytest.mark.parametrize(("doc", "target"), relative_links())
def test_relative_link_resolves(doc, target):
    path, _, anchor = target.partition("#")
    file = (ROOT / doc).parent / path if path else ROOT / doc
    assert file.exists(), f"{doc}: {target} points to a missing file"
    if anchor and file.suffix == ".md":
        assert anchor in anchors(file), f"{doc}: {target} points to a missing heading"


def test_slug_matches_github():
    assert slug("8. Running") == "8-running"
    assert slug("Developing on Windows") == "developing-on-windows"
    assert slug("3. Cited answer, RAG (9–17)") == "3-cited-answer-rag-917"


# --- the mock scenario table (frontend.md §8)


def scenario_table() -> list[tuple[tuple[str, ...], str]]:
    """(keywords, scenario name) for each row of the §8 table."""
    text = (ROOT / "frontend/frontend.md").read_text(encoding="utf-8")
    section = text.split("## 8. Running", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and (name := re.fullmatch(r"`(\w+)`", cells[2])):
            rows.append((tuple(re.findall(r'"([^"]+)"', cells[0])), name.group(1)))
    return rows


def test_the_table_lists_every_scenario_in_order():
    assert [name for _, name in scenario_table()] == [s.name for s in SCENARIOS]


def test_the_table_keywords_match_the_mock():
    assert {name: keywords for keywords, name in scenario_table()} == {
        s.name: s.keywords for s in SCENARIOS
    }


@pytest.mark.parametrize(
    ("keyword", "name"),
    [(keyword, name) for keywords, name in scenario_table() for keyword in keywords],
)
def test_each_keyword_triggers_its_scenario(keyword, name):
    assert select_scenario(f"Please {keyword.upper()} now").name == name


def test_a_question_without_keywords_gets_the_default():
    default = next(name for keywords, name in scenario_table() if not keywords)
    assert select_scenario("What is the travel policy?").name == default


# --- the demo script


def demo_prompts() -> list[tuple[str, str]]:
    """(prompt, scenario) from the demo script's "Prompts at a glance" table."""
    text = (ROOT / "demo-script.md").read_text(encoding="utf-8")
    section = text.split("## Prompts at a glance", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 4 and (name := re.fullmatch(r"`(\w+)`", cells[3])):
            rows.append((cells[2], name.group(1)))
    return rows


def test_the_demo_covers_every_scenario():
    assert {name for _, name in demo_prompts()} == {s.name for s in SCENARIOS}


@pytest.mark.parametrize(("prompt", "name"), demo_prompts())
def test_each_demo_prompt_triggers_its_scenario(prompt, name):
    assert select_scenario(prompt).name == name


def test_the_demo_steps_ask_the_listed_prompts():
    text = (ROOT / "demo-script.md").read_text(encoding="utf-8")
    steps = text.split("## 1. ", 1)[1]
    for prompt, _ in demo_prompts():
        assert prompt.rstrip("?.") in steps, f"{prompt!r} is not used in the steps"


# --- the README's demo users


def test_the_readme_lists_the_mock_demo_users():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for username, (password, _) in DEMO_USERS.items():
        assert f"| `{username}` | `{password}` |" in readme
