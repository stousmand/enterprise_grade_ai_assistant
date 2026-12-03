"""The AST sandbox for generated plans (BE-15)."""

import pytest

from assistant.security.sandbox import (
    MAX_SEQUENCE,
    PlanFailed,
    SandboxLimitExceeded,
    SandboxTimeout,
    SandboxViolation,
    check_plan,
    run_plan,
)

CALLS: list[tuple] = []


def search(query, **filters):
    CALLS.append(("search", query, filters))
    return [f"doc-{i}" for i in range(10)]


def filter_by(docs, **criteria):
    return [d for d in docs if d.endswith(str(criteria.get("ending", "")))]


def batch(docs, size=4):
    return [docs[i : i + size] for i in range(0, len(docs), size)]


def analyze(docs, question):
    return {"documents": len(docs), "question": question}


FUNCTIONS = {"search": search, "filter_by": filter_by, "batch": batch, "analyze": analyze}


@pytest.fixture(autouse=True)
def clear_calls():
    CALLS.clear()


# --- valid plans run


def test_a_valid_plan_runs_and_returns_its_last_expression():
    plan = (
        'incidents = search("outage", document_type="incident_report")\n'
        'findings = [analyze(b, "root cause") for b in batch(incidents, size=4)]\n'
        "findings"
    )
    result = run_plan(plan, FUNCTIONS)

    assert result.value == [
        {"documents": 4, "question": "root cause"},
        {"documents": 4, "question": "root cause"},
        {"documents": 2, "question": "root cause"},
    ]
    assert CALLS == [("search", "outage", {"document_type": "incident_report"})]
    assert result.steps == 3


def test_a_plan_can_assign_result_and_use_basic_control_flow():
    plan = """
docs = filter_by(search("audit"), ending="1")
groups = []
for group in batch(docs, size=1):
    if len(group) > 0 and not group[0].startswith("x"):
        groups.append(analyze(group, "who changed what"))
    else:
        continue
total = sum([g["documents"] for g in groups]) + 0
result = {"groups": groups, "total": total}
"""
    value = run_plan(plan, FUNCTIONS).value
    assert value["total"] == 1
    assert value["groups"] == [{"documents": 1, "question": "who changed what"}]


def test_safe_builtins_and_methods_work():
    plan = 'names = sorted(set(["b", "a", "b"]))\n", ".join(names).upper()'
    assert run_plan(plan, FUNCTIONS).value == "A, B"


# --- attacks are rejected before anything runs

ATTACKS = [
    ("import os", "forbidden import"),
    ("from os import system", "forbidden import"),
    ('__import__("os").system("id")', "forbidden name '__import__'"),
    ("().__class__.__bases__", "forbidden attribute '__class__'"),
    ('open("/etc/passwd").read()', "forbidden call 'open'"),
    ('exec("print(1)")', "forbidden call 'exec'"),
    ('eval("1+1")', "forbidden call 'eval'"),
    ('getattr(search, "__globals__")', "forbidden call 'getattr'"),
    ("search.__globals__", "forbidden attribute '__globals__'"),
    ('"{0.__class__}".format(1)', "forbidden attribute 'format'"),
    ("f = search\nf('x')", "forbidden call 'f'"),
    ("(lambda: 1)()", "forbidden lambda"),
    ("def f():\n    pass", "forbidden function definition"),
    ("class A:\n    pass", "forbidden class definition"),
    ("try:\n    pass\nexcept Exception:\n    pass", "forbidden try"),
    ("2 ** 10", "forbidden power operator (**)"),
    ("_tick = 1", "forbidden name '_tick'"),
    ("search(**{'q': 1})", "forbidden keyword unpacking (**)"),
    ("[*search('x')]", "forbidden star unpacking"),
    ('f"{search}"', "forbidden f-string"),
    ("global x", "forbidden global"),
    ("with open('x') as f:\n    pass", "forbidden with"),
    ("del CALLS", "forbidden del"),
    ("x = 1 if (y := 2) else 3", "forbidden walrus (:=)"),
]


@pytest.mark.parametrize(("plan", "message"), ATTACKS)
def test_each_attack_is_rejected_before_it_runs(plan, message):
    with pytest.raises(SandboxViolation) as raised:
        run_plan(plan + "\nsearch('ran')", FUNCTIONS)
    assert message in str(raised.value)
    assert CALLS == []  # nothing ran, not even the harmless call after the attack


def test_the_error_names_the_construct_and_its_line():
    with pytest.raises(SandboxViolation, match=r"forbidden import \(line 2\)"):
        check_plan("x = 1\nimport os")


def test_a_syntax_error_is_a_violation():
    with pytest.raises(SandboxViolation, match="syntax error"):
        check_plan("for x in")


def test_an_over_long_plan_is_rejected():
    with pytest.raises(SandboxViolation, match="too long"):
        check_plan("x = 1\n" * 2000)


def test_deep_nesting_is_rejected():
    with pytest.raises(SandboxViolation):
        check_plan("(" * 1000 + "1" + ")" * 1000)


def test_only_the_given_functions_are_callable():
    with pytest.raises(SandboxViolation, match="forbidden call 'analyze'"):
        run_plan("analyze([], 'q')", {"search": search})


# --- limits while running


@pytest.mark.parametrize(
    "plan",
    [
        "while True:\n    pass",
        "x = 0\nwhile x >= 0:\n    x += 1",
        "for i in range(10):\n    for j in range(10):\n"
        "        for k in range(10):\n            pass",
        "[[1 for a in range(100)] for b in range(100)]",
    ],
)
def test_an_infinite_or_long_loop_hits_the_loop_bound(plan):
    with pytest.raises(SandboxLimitExceeded, match="loop bound"):
        run_plan(plan, FUNCTIONS, max_steps=500)


def test_a_slow_loop_hits_the_timeout(monkeypatch):
    import assistant.security.sandbox as sandbox

    clock = iter(range(0, 10_000, 1))
    monkeypatch.setattr(sandbox.time, "monotonic", lambda: next(clock))
    with pytest.raises(SandboxTimeout, match="timed out after 5s"):
        run_plan("while True:\n    pass", FUNCTIONS, max_steps=10**9, timeout=5)


@pytest.mark.parametrize(
    "plan",
    [
        '"a" * 100000000',
        "[0] * 100000000",
        "list(range(100000000))",
        "x = 'ab'\nfor i in range(20):\n    x = x + x",
        "x = 99999999\nfor i in range(20):\n    x = x * x",
        "x = 'ab'\nfor i in range(20):\n    x += x",
    ],
)
def test_memory_and_cpu_bombs_are_stopped(plan):
    with pytest.raises(SandboxLimitExceeded):
        run_plan(plan, FUNCTIONS)


def test_sequences_up_to_the_limit_are_fine():
    assert len(run_plan(f'"a" * {MAX_SEQUENCE}', FUNCTIONS).value) == MAX_SEQUENCE


def test_a_runtime_error_is_wrapped():
    with pytest.raises(PlanFailed, match="ZeroDivisionError"):
        run_plan("1 / 0", FUNCTIONS)
    with pytest.raises(PlanFailed, match="KeyError"):
        run_plan('{}["missing"]', FUNCTIONS)


def test_builtins_are_not_reachable():
    with pytest.raises(SandboxViolation, match="forbidden call 'print'"):
        run_plan("print(1)", FUNCTIONS)
    with pytest.raises(PlanFailed, match="NameError"):
        run_plan("x = Exception", FUNCTIONS)
