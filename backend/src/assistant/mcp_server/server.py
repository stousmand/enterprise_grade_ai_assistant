"""The MCP server: employee directory, service catalog and incident records.

The data is dummy JSON in `data/`, consistent with the document corpus. The
server has no notion of users: the assistant's tool registry decides who may
call it (analysts and admins, spec §4), and the server only ever runs as the
assistant's own child process over stdio.
"""

import json
import re
from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from pydantic import Field

DATA_DIR = Path(__file__).parent / "data"
MAX_LIMIT = 20

# Words that say what to look for rather than which one.
_FILLER = frozenset(
    "a an and the of for in on who is are team teams people staff employee employees "
    "member members find list show".split()
)

mcp = FastMCP("bank-directory")


@cache
def load(name: str) -> tuple[dict[str, Any], ...]:
    return tuple(json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8")))


def _terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9-]+", query.lower())
    return [word for word in words if word not in _FILLER]


def _matches(record: dict[str, Any], terms: list[str], fields: tuple[str, ...]) -> bool:
    text = " ".join(str(record.get(field) or "") for field in fields).lower()
    return all(term in text for term in terms)


Limit = Annotated[int, Field(ge=1, le=MAX_LIMIT, description="Most records to return")]


@mcp.tool
def employee_directory(
    query: Annotated[str, Field(min_length=1, max_length=200, description="Name, team or role")],
    limit: Limit = 5,
) -> list[dict[str, Any]]:
    """Find employees by name, title, team or department. Returns name, title, team, manager."""
    terms = _terms(query)
    fields = ("name", "title", "team", "department")
    found = [dict(record) for record in load("employees") if _matches(record, terms, fields)]
    return found[:limit]


@mcp.tool
def service_catalog(
    service: Annotated[
        str | None, Field(max_length=100, description="Service name, or part of it")
    ] = None,
    owner_team: Annotated[str | None, Field(max_length=100, description="Owning team")] = None,
    limit: Limit = 10,
) -> list[dict[str, Any]]:
    """Look up services: owning team, tier, on-call contact, dependencies and runbooks."""
    found = []
    for record in load("services"):
        if service and service.lower().replace(" ", "-") not in record["service"]:
            continue
        if owner_team and owner_team.lower() not in record["owner_team"].lower():
            continue
        found.append(dict(record))
    return found[:limit]


@mcp.tool
def incident_records(
    service: Annotated[
        str | None, Field(max_length=100, description="Affected service, or part of it")
    ] = None,
    severity: Literal["sev1", "sev2", "sev3"] | None = None,
    since: Annotated[date | None, Field(description="Opened on or after (YYYY-MM-DD)")] = None,
    limit: Limit = 10,
) -> list[dict[str, Any]]:
    """List incidents, newest first, filtered by service, severity and opening date."""
    found = []
    for record in load("incidents"):
        if service and service.lower().replace(" ", "-") not in record["service"]:
            continue
        if severity and record["severity"] != severity:
            continue
        if since and date.fromisoformat(record["opened"]) < since:
            continue
        found.append(dict(record))
    found.sort(key=lambda record: record["opened"], reverse=True)
    return found[:limit]
