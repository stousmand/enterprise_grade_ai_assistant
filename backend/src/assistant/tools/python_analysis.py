"""`python_analysis`: pandas over this turn's data, run in the plan sandbox (spec §8).

The model writes a short plan, checked and limited by `security.sandbox` exactly
like an RLM plan. The plan never touches pandas itself: it calls the helpers
below, which run pandas on plain rows and hand back plain lists and dicts. That
keeps every pandas method that reads or writes files (`to_csv`, `read_*`) and
every one that evaluates strings (`eval`, `query`) out of the plan's reach.

The data is what earlier tools returned in this turn, by tool name:
`rows("knowledge_search")`, `rows("employee_directory")`…
"""

import asyncio
import json
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from assistant.security.sandbox import MAX_PLAN_CHARS, run_plan
from assistant.tools.base import MAX_DATA_ROWS, ToolContext, ToolOutput, ToolSpec

TIMEOUT_SECONDS = 5.0
MAX_ROWS = 1_000  # rows a dataset may hold before the plan sees it


class PythonAnalysisArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=1,
        max_length=MAX_PLAN_CHARS,
        description=(
            "A short plan. Call rows(name) for a dataset, then where(rows, **equals), "
            "count_by(rows, column), group_mean(rows, by, column), describe(rows, column), "
            "top(rows, column, n) or columns(rows). The value of the last line, or of "
            "`result`, is returned."
        ),
    )


def _plain(value: Any) -> Any:
    """pandas and numpy values as plain JSON types."""
    def convert(item: Any) -> Any:
        return item.item() if hasattr(item, "item") else str(item)

    return json.loads(json.dumps(value, default=convert))


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected a list of rows")
    return pd.DataFrame(rows[:MAX_ROWS])


def _column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        raise ValueError(f"no column {column!r}; columns are {', '.join(map(str, frame.columns))}")
    return frame[column]


class Helpers:
    """The functions a plan may call, over one turn's datasets."""

    def __init__(self, datasets: dict[str, list[dict[str, Any]]]) -> None:
        self.datasets = datasets

    def functions(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "columns": self.columns,
            "where": self.where,
            "count_by": self.count_by,
            "group_mean": self.group_mean,
            "describe": self.describe,
            "top": self.top,
        }

    def rows(self, name: str) -> list[dict[str, Any]]:
        if name not in self.datasets:
            known = ", ".join(sorted(self.datasets)) or "none yet"
            raise ValueError(f"no dataset {name!r}; available: {known}")
        return list(self.datasets[name][:MAX_ROWS])

    def columns(self, rows: list[dict[str, Any]]) -> list[str]:
        return [str(column) for column in _frame(rows).columns]

    def where(self, rows: list[dict[str, Any]], **equals: Any) -> list[dict[str, Any]]:
        frame = _frame(rows)
        for column, value in equals.items():
            frame = frame[_column(frame, column) == value]
        return _plain(frame.to_dict("records"))

    def count_by(self, rows: list[dict[str, Any]], column: str) -> dict[str, int]:
        counts = _column(_frame(rows), column).astype(str).value_counts()
        return _plain(counts.to_dict())

    def group_mean(self, rows: list[dict[str, Any]], by: str, column: str) -> dict[str, float]:
        frame = _frame(rows)
        values = pd.to_numeric(_column(frame, column), errors="coerce")
        means = values.groupby(_column(frame, by).astype(str)).mean().round(3)
        return _plain(means.dropna().to_dict())

    def describe(self, rows: list[dict[str, Any]], column: str) -> dict[str, Any]:
        values = pd.to_numeric(_column(_frame(rows), column), errors="coerce").dropna()
        if values.empty:
            return {"count": 0}
        return _plain(
            {
                "count": int(values.count()),
                "mean": round(float(values.mean()), 3),
                "min": values.min(),
                "max": values.max(),
            }
        )

    def top(self, rows: list[dict[str, Any]], column: str, n: int = 5) -> list[dict[str, Any]]:
        frame = _frame(rows)
        _column(frame, column)
        n = max(1, min(int(n), MAX_DATA_ROWS))
        return _plain(frame.sort_values(column, ascending=False).head(n).to_dict("records"))


def _summary(value: Any) -> str:
    if isinstance(value, list):
        return f"{len(value)} rows"
    if isinstance(value, dict):
        return f"{len(value)} values"
    return str(value)[:80]


async def python_analysis(context: ToolContext, args: PythonAnalysisArgs) -> ToolOutput:
    helpers = Helpers(context.datasets)
    result = await asyncio.to_thread(
        run_plan, args.code, helpers.functions(), timeout=TIMEOUT_SECONDS
    )
    value = _plain(result.value)
    if isinstance(value, list):
        value = value[:MAX_DATA_ROWS]
    return ToolOutput(summary=_summary(value), data=value)


SPEC = ToolSpec(
    name="python_analysis",
    description=(
        "Analyse rows that earlier tools returned in this conversation turn (counts, "
        "averages, top-N, filters) with a short sandboxed plan. Datasets are named after "
        "the tool that produced them, for example rows('knowledge_search')."
    ),
    args=PythonAnalysisArgs,
    run=python_analysis,
)
