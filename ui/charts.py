"""Plotly styling shared by every chart, so the whole app reads as one system."""
import plotly.graph_objects as go
import plotly.io as pio

from src.config import MODE_COLORS

INK, MUTED, GRID = "#17262E", "#55666E", "#DCE5E8"
SINGLE = "#0E6E7E"                       # one-series charts
ACCENT = "#E8A317"                       # highlight one bar among many
SEQUENTIAL = ["#E3F1F2", "#A9D5D8", "#5FAEB4", "#0E6E7E", "#0A3F49"]   # light -> dark, one hue
DIVERGING = [[0, "#1F5FA8"], [0.5, "#EEF1F2"], [1, "#D1345B"]]          # neutral grey midpoint
MODE_ORDER = list(MODE_COLORS)

pio.templates["tourism"] = go.layout.Template(layout=dict(
    font=dict(family="Instrument Sans, sans-serif", color=INK, size=13),
    title=dict(font=dict(family="Bricolage Grotesque, sans-serif", size=17, color=INK), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=list(MODE_COLORS.values()),
    xaxis=dict(gridcolor=GRID, linecolor="#C5D2D6", zerolinecolor="#C5D2D6", tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, linecolor="#C5D2D6", zerolinecolor="#C5D2D6", tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="", font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family="Instrument Sans, sans-serif", color=INK)),
    margin=dict(l=8, r=8, t=48, b=8),
    bargap=0.28,
    coloraxis=dict(colorscale=SEQUENTIAL, colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=MUTED))),
))
pio.templates.default = "tourism"


def style(fig, height=380, title=None):
    fig.update_layout(height=height, template="tourism")
    if title:
        fig.update_layout(title_text=title)
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0, textangle=0, cliponaxis=False)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def show(fig, height=380, title=None, key=None):
    import streamlit as st
    st.plotly_chart(style(fig, height, title), width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
