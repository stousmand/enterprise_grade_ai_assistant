import pytest

pytest_plugins = ["pytester"]


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `live` unless the run selects them with `-m live`."""
    if "live" in (config.getoption("markexpr") or ""):
        return
    skip_live = pytest.mark.skip(reason="needs real services; run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
