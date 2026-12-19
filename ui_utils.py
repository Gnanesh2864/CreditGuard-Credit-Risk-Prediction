"""Shared styling, artifact loaders, and UI helpers for CreditGuard Streamlit app."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from ml.config import REPORTS_DIR, RISK_COLORS
from ml.data_loader import load_clean_dataset, load_data_quality_report
from ml.predict import load_trained_model


def inject_custom_css() -> None:
    """Apply clean, restrained FinTech navy-and-blue styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background-color: #0f2540;
            color: #f1f5f9;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span {
            color: #e2e8f0 !important;
            font-weight: 500;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
            background-color: #1d4ed8 !important;
            border-radius: 0.5rem;
        }
        .cg-hero {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #2563eb;
            border-radius: 0.75rem;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .cg-hero h1 {
            color: #102a43;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .cg-hero p {
            color: #486581;
            font-size: 0.95rem;
            margin: 0;
        }
        .cg-kpi {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 0.75rem;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(16, 42, 67, 0.04);
            height: 100%;
        }
        .cg-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #627d98;
            margin-bottom: 0.35rem;
        }
        .cg-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #102a43;
            line-height: 1.2;
        }
        .cg-kpi-sub {
            font-size: 0.78rem;
            color: #627d98;
            margin-top: 0.25rem;
        }
        .cg-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .cg-disclaimer {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-radius: 0.6rem;
            padding: 0.75rem 1rem;
            font-size: 0.85rem;
            color: #1e3a8a;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
        }
        .cg-warn {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-radius: 0.6rem;
            padding: 0.75rem 1rem;
            font-size: 0.85rem;
            color: #92400e;
            margin-bottom: 1rem;
        }
        .cg-tag-actual {
            background: #dbeafe;
            color: #1e40af;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .cg-tag-pred {
            background: #fef3c7;
            color: #92400e;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .cg-section-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #102a43;
            margin: 1rem 0 0.5rem 0;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 0.75rem;
            padding: 0.85rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="cg-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "#102a43") -> None:
    st.markdown(
        f"""
        <div class="cg-kpi">
            <div class="cg-kpi-label">{label}</div>
            <div class="cg-kpi-value" style="color: {accent};">{value}</div>
            <div class="cg-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(category: str) -> str:
    color = RISK_COLORS.get(category, "#475569")
    bg = {
        "Low Risk": "#ecfdf5",
        "Medium Risk": "#fffbeb",
        "High Risk": "#fef2f2",
    }.get(category, "#f1f5f9")
    return (
        f'<span class="cg-badge" style="color:{color}; background:{bg}; border:1px solid {color}40;">'
        f"{category}</span>"
    )


def render_educational_banner() -> None:
    st.markdown(
        """
        <div class="cg-disclaimer">
            <strong>Educational Decision-Support Prototype:</strong> CreditGuard estimates statistical
            default probabilities from historical public data (UCI Default of Credit Card Clients).
            Results are <strong>not</strong> bank lending decisions, credit approvals/rejections, or guaranteed outcomes.
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig, height: int = 360):
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", color="#102a43", size=12),
        margin=dict(l=40, r=25, t=48, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    )
    return fig


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name: str | None = None):
    return load_trained_model(model_name=model_name)


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    return load_clean_dataset()


@st.cache_data(show_spinner=False)
def get_cached_json(filename: str) -> dict[str, Any]:
    path = REPORTS_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_cached_quality_report() -> dict[str, Any]:
    return load_data_quality_report()
