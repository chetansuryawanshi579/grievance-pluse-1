"""Optional Plotly charts with a built-in Streamlit fallback."""
from __future__ import annotations

from importlib import import_module
from typing import Any, Callable

import pandas as pd


def load_plotly_express(importer: Callable[[str], Any] | None = None) -> Any | None:
    """Load Plotly Express when present; only treat Plotly's absence as optional."""
    try:
        return (importer or import_module)("plotly.express")
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("plotly"):
            raise
        return None


def show_line_chart(streamlit: Any, plotly: Any | None, data: pd.DataFrame,
                    x: str, y: str, title: str) -> None:
    if plotly is not None:
        figure = plotly.line(data, x=x, y=y, markers=True, title=title)
        figure.update_layout(xaxis_title="Week starting", yaxis_title="Cases",
                             margin=dict(l=20, r=20, t=45, b=20))
        streamlit.plotly_chart(figure, width="stretch")
        return
    streamlit.caption(f"{title} · built-in chart fallback (Plotly is not installed).")
    streamlit.line_chart(data.set_index(x)[[y]], width="stretch")


def show_bar_chart(streamlit: Any, plotly: Any | None, data: pd.DataFrame,
                   x: str, y: str, title: str) -> None:
    if plotly is not None:
        streamlit.plotly_chart(plotly.bar(data, x=x, y=y, title=title), width="stretch")
        return
    streamlit.caption(f"{title} · built-in chart fallback (Plotly is not installed).")
    streamlit.bar_chart(data.set_index(x)[[y]], width="stretch")
