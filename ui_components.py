"""
ui_components.py
Komponen antarmuka pengguna (UI) dan visualisasi Plotly untuk
Dashboard Klasifikasi Kerapian Sepatu.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


# ===========================================================================
# 1. PEMUATAN CSS & KOMPONEN GLOBAL
# ===========================================================================

def load_css(css_path: Path) -> None:
    """Menyuntikkan file style.css eksternal ke aplikasi Streamlit."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_hero_header(config: dict[str, Any]) -> None:
    """Menampilkan Hero Header di bagian atas halaman."""
    badges_html = "".join(
        f'<span class="hero-badge {"hero-badge-accent" if i == len(config["badges"]) - 1 else ""}">{b}</span>'
        for i, b in enumerate(config["badges"])
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badges">{badges_html}</div>
            <h1>{config["hero_title"]}</h1>
            <p>{config["hero_subtitle"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand(config: dict[str, Any]) -> None:
    """Menampilkan kartu branding di bagian atas sidebar."""
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="brand-icon">{config["page_icon"]}</div>
            <h3>{config["sidebar_title"]}</h3>
            <span>{config["sidebar_subtitle"]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_about(config: dict[str, Any]) -> None:
    """Menampilkan kartu Tentang Aplikasi di sidebar."""
    st.markdown(
        f"""
        <div class="sidebar-about">
            <strong>Tentang Aplikasi</strong><br>
            {config["about_text"]}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer(config: dict[str, Any]) -> None:
    """Menampilkan footer aplikasi di bagian bawah halaman."""
    st.markdown("---")
    st.markdown(
        f'<div class="app-footer">{config["footer_text"]}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str, icon: str = "👟") -> None:
    """Menampilkan tampilan empty state yang ramah sebelum ada gambar/prediksi."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-icon">{icon}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# 2. KARTU HASIL & GRAFIK HALAMAN PREDIKSI
# ===========================================================================

def render_prediction_card(
    display_label: str,
    is_tidy: bool,
    confidence_pct: float,
    palette: dict[str, str],
) -> None:
    """Menampilkan kartu hasil utama (Rapi / Tidak Rapi) beserta penjelasan singkat."""
    if is_tidy:
        card_cls = "result-rapi"
        icon = "✅"
        judul = "SEPATU RAPI"
        desc = (
            f"Susunan sepatu terdeteksi <strong>Rapi</strong> dengan tingkat keyakinan "
            f"<strong>{confidence_pct:.1f}%</strong>. Sepatu tersusun sejajar, teratur, "
            "dan area rak tampak terorganisir."
        )
    else:
        card_cls = "result-tidak-rapi"
        icon = "⚠️"
        judul = "SEPATU TIDAK RAPI"
        desc = (
            f"Susunan sepatu terdeteksi <strong>{display_label}</strong> dengan tingkat "
            f"keyakinan <strong>{confidence_pct:.1f}%</strong>. Posisi sepatu tampak tersebar, "
            "tumpang tindih, atau tidak sejajar."
        )

    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <div style="font-size:44px;line-height:1;">{icon}</div>
            <div class="result-tag" style="margin-top:8px;">HASIL KLASIFIKASI MODEL</div>
            <h2>{judul}</h2>
            <p class="result-desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_confidence_gauge(
    confidence_pct: float,
    is_tidy: bool,
    palette: dict[str, str],
) -> go.Figure:
    """Membuat gauge chart Plotly untuk skor keyakinan prediksi."""
    bar_color = palette["success"] if is_tidy else palette["danger"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence_pct, 1),
            number={"suffix": "%", "font": {"size": 34, "weight": "bold"}},
            title={"text": "Tingkat Keyakinan (Confidence)", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(148, 163, 184, 0.15)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(148, 163, 184, 0.14)"},
                    {"range": [50, 75], "color": "rgba(2, 132, 199, 0.12)"},
                    {"range": [75, 100], "color": "rgba(13, 148, 136, 0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_probability_bar(
    class_labels: list[str],
    probabilities: np.ndarray,
    palette: dict[str, str],
) -> go.Figure:
    """Membuat horizontal bar chart Plotly untuk probabilitas tiap kelas."""
    pcts = [float(p) * 100.0 for p in probabilities]
    colors = [
        palette["success"] if lbl.lower() == "rapi" else palette["danger"]
        for lbl in class_labels
    ]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=class_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in pcts],
            textposition="auto",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Distribusi Probabilitas Kelas",
        height=205,
        margin=dict(l=10, r=20, t=40, b=15),
        xaxis=dict(range=[0, 105], title="Probabilitas (%)", showgrid=True),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ===========================================================================
# 3. GRAFIK HALAMAN PERFORMA MODEL
# ===========================================================================

def create_confusion_matrix_heatmap(
    cm: list[list[int]],
    labels: list[str],
    palette: dict[str, str],
) -> go.Figure:
    """Membuat heatmap confusion matrix interaktif menggunakan Plotly."""
    z = np.array(cm)
    total = int(z.sum()) if z.sum() else 1
    annotations_text = [
        [f"<b>{val}</b><br>({val / total * 100:.1f}%)" for val in row]
        for row in z
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=annotations_text,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale=[
                [0.0, "#E6FFFA"],
                [0.5, "#2DD4BF"],
                [1.0, palette["primary"]],
            ],
            showscale=True,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Out-of-Fold 5-Fold CV)",
        xaxis_title="Label Prediksi",
        yaxis_title="Label Aktual",
        yaxis=dict(autorange="reversed"),
        height=370,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_roc_curve_chart(
    fpr: list[float],
    tpr: list[float],
    roc_auc: float,
    palette: dict[str, str],
) -> go.Figure:
    """Membuat grafik kurva ROC interaktif menggunakan Plotly."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines+markers",
            name=f"Extra Trees (AUC = {roc_auc:.4f})",
            line=dict(color=palette["primary"], width=3),
            marker=dict(size=6, color=palette["secondary"]),
            fill="tozeroy",
            fillcolor="rgba(13, 148, 136, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.50)",
            line=dict(color="#94A3B8", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Kurva ROC (AUC = {roc_auc:.2%})",
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)",
        xaxis=dict(range=[0, 1.02]),
        yaxis=dict(range=[0, 1.04]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=370,
        margin=dict(l=20, r=20, t=50, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_feature_importance_chart(
    top_features: list[dict[str, Any]],
    palette: dict[str, str],
) -> go.Figure:
    """Membuat horizontal bar chart fitur paling berpengaruh."""
    df_fi = pd.DataFrame(top_features).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df_fi["importance"],
            y=df_fi["feature"],
            orientation="h",
            marker=dict(
                color=df_fi["importance"],
                colorscale=[[0.0, palette["secondary"]], [1.0, palette["primary"]]],
            ),
            text=[f"{v:.4f}" for v in df_fi["importance"]],
            textposition="outside",
            hovertemplate="Fitur: %{y}<br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    max_x = float(df_fi["importance"].max()) * 1.18 if not df_fi.empty else 0.1
    fig.update_layout(
        title="Top 10 Fitur Paling Berpengaruh (Extra Trees)",
        xaxis_title="Skor Kepentingan (Mean Decrease in Impurity)",
        yaxis_title="",
        xaxis=dict(range=[0, max_x]),
        height=390,
        margin=dict(l=20, r=30, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_fold_performance_chart(
    fold_metrics: list[dict[str, Any]],
    palette: dict[str, str],
) -> go.Figure:
    """Membuat grafik perbandingan Accuracy dan F1-Macro per fold."""
    df_fold = pd.DataFrame(fold_metrics)
    folds = [f"Fold {f}" for f in df_fold["fold"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Accuracy",
            x=folds,
            y=df_fold["accuracy"] * 100,
            marker_color=palette["primary"],
            text=[f"{v*100:.1f}%" for v in df_fold["accuracy"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1-Macro",
            x=folds,
            y=df_fold["f1_macro"] * 100,
            marker_color=palette["secondary"],
            text=[f"{v*100:.1f}%" for v in df_fold["f1_macro"]],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Konsistensi Performa per Fold (5-Fold Stratified CV)",
        barmode="group",
        yaxis=dict(range=[0, 105], title="Skor (%)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ===========================================================================
# 4. KOMPONEN HALAMAN TENTANG DATASET & PANDUAN
# ===========================================================================

def create_dataset_donut_chart(
    class_counts: dict[str, int],
    palette: dict[str, str],
) -> go.Figure:
    """Membuat donut chart distribusi kelas dataset."""
    labels = list(class_counts.keys())
    values = list(class_counts.values())
    colors = [palette["success"], palette["danger"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent+value",
                hovertemplate="%{label}: %{value} citra (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Distribusi Kelas Dataset",
        height=340,
        margin=dict(l=15, r=15, t=50, b=20),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_sample_gallery(gallery_dir: Path) -> None:
    """Menampilkan galeri contoh gambar kelas Rapi & Tidak Rapi dari assets/images/."""
    items = [
        ("rapi_1.jpg", "Contoh Rapi #1", "Sepatu tersusun sejajar di rak dengan jarak teratur.", True),
        ("rapi_2.jpg", "Contoh Rapi #2", "Arah sepatu seragam dan area sekitar rak bersih.", True),
        ("tidak_rapi_1.jpg", "Contoh Tidak Rapi #1", "Sepatu tersebar acak dan tidak berpasangan sejajar.", False),
        ("tidak_rapi_2.jpg", "Contoh Tidak Rapi #2", "Posisi sepatu bertumpuk dan keluar dari barisan rak.", False),
    ]

    cols = st.columns(4, gap="medium")
    for col, (filename, title, caption, is_tidy) in zip(cols, items):
        img_path = gallery_dir / filename
        badge = "🟢 Rapi" if is_tidy else "🔴 Tidak Rapi"
        with col:
            st.markdown(f"**{badge}**")
            if img_path.exists():
                st.image(Image.open(img_path), caption=f"{title} — {caption}", use_container_width=True)
            else:
                st.markdown(
                    f"""
                    <div class="ui-card" style="text-align:center;min-height:170px;">
                        <div style="font-size:36px;margin-bottom:8px;">{"✅" if is_tidy else "⚠️"}</div>
                        <h4>{title}</h4>
                        <p>[Placeholder] Simpan file contoh di <code>assets/images/{filename}</code></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_guide_cards() -> None:
    """Menampilkan panduan pengambilan foto yang baik untuk klasifikasi."""
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown(
            """
            <div class="ui-card">
                <h4>💡 1. Pencahayaan Merata</h4>
                <p>
                    Pastikan area sepatu memiliki pencahayaan cukup dan tidak terlalu gelap atau
                    <em>backlight</em>. Cahaya yang baik membantu ekstraksi fitur tepi Canny dan
                    tekstur LBP bekerja akurat.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="ui-card">
                <h4>📐 2. Sudut & Bingkai Kamera</h4>
                <p>
                    Ambil foto dari sudut depan atau agak menyerong ke atas sehingga seluruh
                    susunan sepatu terlihat utuh di dalam frame dan tidak terpotong di tepi gambar.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="ui-card">
                <h4>🎯 3. Latar Belakang Bersih</h4>
                <p>
                    Gunakan latar lantai atau rak yang relatif polos serta hindari terlalu banyak
                    objek pengganggu selain sepatu agar fitur tata letak spasial lebih fokus.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
