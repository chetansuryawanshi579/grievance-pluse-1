"""Regression checks for missing chart dependencies in hosted deployments."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.charting import load_plotly_express, show_bar_chart, show_line_chart


ROOT = Path(__file__).resolve().parents[1]


class _StreamlitStub:
    def __init__(self):
        self.captions = []
        self.charts = []

    def caption(self, value):
        self.captions.append(value)

    def line_chart(self, data, **kwargs):
        self.charts.append(("line", data, kwargs))

    def bar_chart(self, data, **kwargs):
        self.charts.append(("bar", data, kwargs))


def test_root_requirements_pins_plotly():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "plotly==6.3.1" in requirements.splitlines()


def test_missing_plotly_loads_builtin_chart_fallbacks():
    def missing_plotly(_module_name):
        raise ModuleNotFoundError("No module named 'plotly'", name="plotly")

    plotly = load_plotly_express(missing_plotly)
    assert plotly is None

    streamlit = _StreamlitStub()
    line_data = pd.DataFrame({"week": ["2026-01-05"], "cases": [4]})
    bar_data = pd.DataFrame({"district": ["Demo district"], "cases": [4]})
    show_line_chart(streamlit, plotly, line_data, "week", "cases", "Weekly cases")
    show_bar_chart(streamlit, plotly, bar_data, "district", "cases", "Cases by district")

    assert [chart[0] for chart in streamlit.charts] == ["line", "bar"]
    assert all("Plotly is not installed" in caption for caption in streamlit.captions)


def test_unrelated_missing_module_is_not_hidden():
    def missing_numpy(_module_name):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    try:
        load_plotly_express(missing_numpy)
    except ModuleNotFoundError as exc:
        assert exc.name == "numpy"
    else:
        raise AssertionError("An unrelated dependency error must not be swallowed.")
