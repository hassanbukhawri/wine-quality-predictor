"""
ui.py
=====
Gradio interface for the Wine Quality Predictor.

Tabs:
  1. Wine Analyzer     — input sliders + quality score meter + consensus
  2. Data Explorer     — distributions, heatmap, feature boxplots
  3. Model Performance — metrics table, confusion matrix, ROC curve
  4. Feature Importance
  5. Dataset Info
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from data_loader import encode_input, FEATURE_COLS, BINARY_LABELS
from models import (
    predict_score_all, predict_binary_proba_all, MODEL_COLORS,
)
from evaluation import (
    make_metrics_html, make_confusion_matrix_chart, make_roc_chart,
    make_feature_importance_chart, make_quality_distribution_chart,
    make_correlation_heatmap, make_feature_box_chart,
)


# ─────────────────────────────────────────────
# Quality Meter chart
# ─────────────────────────────────────────────
def make_quality_meter(score_preds: dict, bin_probas: dict) -> plt.Figure:
    """
    Left: horizontal bar consensus meter per model showing predicted score.
    Right: average Premium probability gauge.
    """
    model_names  = list(score_preds.keys())
    scores       = [score_preds[n] for n in model_names]
    avg_score    = np.mean(scores)
    avg_premium  = np.mean(list(bin_probas.values()))
    consensus    = len(set(scores)) == 1

    fig = plt.figure(figsize=(13, 5))
    fig.patch.set_facecolor("#fafafa")

    # ── Left: score bars per model ────────────────────────────────────
    ax1 = fig.add_axes([0.04, 0.15, 0.54, 0.72])
    cmap = plt.cm.RdYlGn
    bar_colors = [MODEL_COLORS[n] for n in model_names]

    bars = ax1.barh(model_names, scores, color=bar_colors,
                    height=0.5, zorder=3)
    ax1.set_xlim(0, 10)
    ax1.set_xlabel("Predicted Quality Score", fontsize=10)
    ax1.set_title("Quality Score — Per Model", fontsize=11, fontweight="bold")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax1.set_axisbelow(True)

    # Score labels on bars
    for bar, val in zip(bars, scores):
        ax1.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", fontsize=11, fontweight="bold")

    # Quality bands background
    for x0, x1, col, lbl in [
        (0, 4,  "#fde8e8", "Poor"),
        (4, 6,  "#fef9e7", "Average"),
        (6, 8,  "#eafaf1", "Good"),
        (8, 10, "#d5f5e3", "Excellent"),
    ]:
        ax1.axvspan(x0, x1, alpha=0.25, color=col, zorder=0)
        ax1.text((x0 + x1) / 2, -0.65, lbl, ha="center",
                 fontsize=7.5, color="#888", style="italic")

    # Consensus label
    c_text  = "Consensus: YES" if consensus else f"Consensus: NO  (avg {avg_score:.1f})"
    c_color = "#27ae60" if consensus else "#e67e22"
    ax1.text(0.01, 1.06, c_text, transform=ax1.transAxes,
             fontsize=9, color=c_color, fontweight="bold")

    # ── Right: Premium probability gauge ─────────────────────────────
    ax2 = fig.add_axes([0.64, 0.1, 0.34, 0.8])
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-0.9, 1.15)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # Background arc
    theta_bg = np.linspace(np.pi, 0, 200)
    ax2.plot(np.cos(theta_bg), np.sin(theta_bg),
             color="#ecf0f1", linewidth=20, solid_capstyle="round")

    # Filled arc
    g_color = "#27ae60" if avg_premium >= 0.5 else "#e74c3c"
    theta_fill = np.linspace(np.pi, np.pi - avg_premium * np.pi, 200)
    ax2.plot(np.cos(theta_fill), np.sin(theta_fill),
             color=g_color, linewidth=20, solid_capstyle="round")

    # Needle
    angle = np.pi - avg_premium * np.pi
    ax2.annotate("", xy=(0.62 * np.cos(angle), 0.62 * np.sin(angle)),
                 xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#2c3e50",
                                 lw=2.5, mutation_scale=18))

    verdict = "PREMIUM" if avg_premium >= 0.5 else "STANDARD"
    ax2.text(0, -0.18, f"{avg_premium:.1%}", ha="center",
             fontsize=18, fontweight="bold", color=g_color)
    ax2.text(0, -0.45, verdict, ha="center", fontsize=12,
             fontweight="bold", color=g_color)
    ax2.text(0, -0.70, "Premium Probability\n(model average)", ha="center",
             fontsize=8.5, color="#666")
    ax2.text(-1.1, -0.12, "0%",   fontsize=8, color="#999")
    ax2.text( 0.9, -0.12, "100%", fontsize=8, color="#999")
    ax2.set_title("Binary Classification", fontsize=11, fontweight="bold", pad=8)

    return fig


# ─────────────────────────────────────────────
# Prediction result HTML
# ─────────────────────────────────────────────
def make_prediction_html(score_preds: dict, bin_probas: dict) -> str:
    rows = ""
    for name in score_preds:
        color   = MODEL_COLORS[name]
        score   = score_preds[name]
        prob    = bin_probas[name]
        verdict = "Premium" if prob >= 0.5 else "Standard"
        v_color = "#27ae60" if prob >= 0.5 else "#c0392b"
        bar_w   = int(prob * 100)

        rows += (
            f"<tr>"
            f"<td style='padding:7px 14px;font-weight:600;color:{color}'>{name}</td>"
            f"<td style='padding:7px 14px;text-align:center;font-size:15px'>"
            f"  <b>{score}</b> / 10"
            f"</td>"
            f"<td style='padding:7px 14px;text-align:center;color:{v_color};font-weight:600'>"
            f"  {verdict}"
            f"</td>"
            f"<td style='padding:7px 14px'>"
            f"  <div style='background:#ecf0f1;border-radius:4px;height:16px;width:180px'>"
            f"    <div style='background:{v_color};width:{bar_w}%;height:100%;border-radius:4px'></div>"
            f"  </div>"
            f"  <span style='font-size:11px'>{prob:.1%}</span>"
            f"</td>"
            f"</tr>"
        )

    avg_score = np.mean(list(score_preds.values()))
    avg_prob  = np.mean(list(bin_probas.values()))
    avg_color = "#27ae60" if avg_prob >= 0.5 else "#c0392b"

    return (
        "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
        "<thead><tr style='background:#f0f0f0'>"
        "<th style='padding:8px 14px;text-align:left'>Model</th>"
        "<th style='padding:8px 14px'>Quality Score</th>"
        "<th style='padding:8px 14px'>Verdict</th>"
        "<th style='padding:8px 14px'>Premium Probability</th>"
        "</tr></thead><tbody>" + rows + "</tbody></table>"
        f"<p style='font-size:12px;color:#555;margin-top:8px'>"
        f"Average score: <b>{avg_score:.1f}</b> &nbsp;|&nbsp; "
        f"Average premium probability: <b style='color:{avg_color}'>{avg_prob:.1%}</b></p>"
    )


# ─────────────────────────────────────────────
# Build App
# ─────────────────────────────────────────────
def build_app(trained: dict, data: dict, metrics: dict,
              importances: dict) -> gr.Blocks:

    scaler       = data["scaler"]
    feature_cols = data["feature_cols"]
    df           = data["df"]
    df_raw       = data["df_raw"]
    y_score_test = data["y_score_test"]
    y_bin_test   = data["y_bin_test"]

    # Pre-render static charts
    dist_fig    = make_quality_distribution_chart(df)
    heatmap_fig = make_correlation_heatmap(df)
    cm_fig      = make_confusion_matrix_chart(metrics, y_score_test)
    roc_fig     = make_roc_chart(metrics, y_bin_test)
    imp_fig     = make_feature_importance_chart(importances)

    # Feature ranges from data
    def slider_range(col):
        return (
            round(float(df_raw[col].min()), 3),
            round(float(df_raw[col].max()), 3),
            round(float(df_raw[col].mean()), 3),
        )

    # ── Prediction callback ────────────────────────────────────────────
    def run_prediction(fixed_acidity, volatile_acidity, citric_acid,
                       residual_sugar, chlorides, free_so2, total_so2,
                       density, ph, sulphates, alcohol, wine_type):
        raw = {
            "fixed acidity":        fixed_acidity,
            "volatile acidity":     volatile_acidity,
            "citric acid":          citric_acid,
            "residual sugar":       residual_sugar,
            "chlorides":            chlorides,
            "free sulfur dioxide":  free_so2,
            "total sulfur dioxide": total_so2,
            "density":              density,
            "pH":                   ph,
            "sulphates":            sulphates,
            "alcohol":              alcohol,
            "wine_type":            1 if wine_type == "White" else 0,
        }
        X            = encode_input(raw, scaler, feature_cols)
        score_preds  = predict_score_all(trained, X)
        bin_probas   = predict_binary_proba_all(trained, X)
        meter_fig    = make_quality_meter(score_preds, bin_probas)
        result_html  = make_prediction_html(score_preds, bin_probas)
        return meter_fig, result_html

    # ── Feature boxplot callback ───────────────────────────────────────
    def update_boxplot(feature):
        return make_feature_box_chart(df, feature)

    # ── Layout ─────────────────────────────────────────────────────────
    with gr.Blocks(title="Wine Quality Predictor", theme=gr.themes.Soft()) as app:

        gr.Markdown(
            """
            # Wine Quality Predictor
            Predicts wine quality score (3-9) and classifies as **Standard** or **Premium**
            using an ensemble of 5 machine learning models trained on the UCI Wine Quality dataset.
            """
        )

        # Tab 1 — Wine Analyzer
        with gr.Tab("Wine Analyzer"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Wine Properties")

                    wine_type = gr.Radio(["Red", "White"], value="Red", label="Wine Type")

                    fa_min,  fa_max,  fa_mean  = slider_range("fixed acidity")
                    va_min,  va_max,  va_mean  = slider_range("volatile acidity")
                    ca_min,  ca_max,  ca_mean  = slider_range("citric acid")
                    rs_min,  rs_max,  rs_mean  = slider_range("residual sugar")
                    cl_min,  cl_max,  cl_mean  = slider_range("chlorides")
                    fs_min,  fs_max,  fs_mean  = slider_range("free sulfur dioxide")
                    ts_min,  ts_max,  ts_mean  = slider_range("total sulfur dioxide")
                    de_min,  de_max,  de_mean  = slider_range("density")
                    ph_min,  ph_max,  ph_mean  = slider_range("pH")
                    su_min,  su_max,  su_mean  = slider_range("sulphates")
                    al_min,  al_max,  al_mean  = slider_range("alcohol")

                    fixed_acidity    = gr.Slider(fa_min, fa_max, value=fa_mean, step=0.1,  label="Fixed Acidity (g/L)")
                    volatile_acidity = gr.Slider(va_min, va_max, value=va_mean, step=0.01, label="Volatile Acidity (g/L)")
                    citric_acid      = gr.Slider(ca_min, ca_max, value=ca_mean, step=0.01, label="Citric Acid (g/L)")
                    residual_sugar   = gr.Slider(rs_min, rs_max, value=rs_mean, step=0.1,  label="Residual Sugar (g/L)")
                    chlorides        = gr.Slider(cl_min, cl_max, value=cl_mean, step=0.001,label="Chlorides (g/L)")
                    free_so2         = gr.Slider(fs_min, fs_max, value=fs_mean, step=1.0,  label="Free Sulfur Dioxide (mg/L)")
                    total_so2        = gr.Slider(ts_min, ts_max, value=ts_mean, step=1.0,  label="Total Sulfur Dioxide (mg/L)")
                    density          = gr.Slider(de_min, de_max, value=de_mean, step=0.0001,label="Density (g/cm3)")
                    ph_slider        = gr.Slider(ph_min, ph_max, value=ph_mean, step=0.01, label="pH")
                    sulphates        = gr.Slider(su_min, su_max, value=su_mean, step=0.01, label="Sulphates (g/L)")
                    alcohol          = gr.Slider(al_min, al_max, value=al_mean, step=0.1,  label="Alcohol (%)")

                    predict_btn = gr.Button("Analyze Wine", variant="primary")

                with gr.Column(scale=2):
                    gr.Markdown("### Prediction Results")
                    result_html = gr.HTML()
                    meter_chart = gr.Plot()

            predict_btn.click(
                fn=run_prediction,
                inputs=[fixed_acidity, volatile_acidity, citric_acid,
                        residual_sugar, chlorides, free_so2, total_so2,
                        density, ph_slider, sulphates, alcohol, wine_type],
                outputs=[meter_chart, result_html],
            )

        # Tab 2 — Data Explorer
        with gr.Tab("Data Explorer"):
            gr.Markdown("### Quality Score Distribution")
            gr.Plot(value=dist_fig)

            gr.Markdown("### Feature Correlation Heatmap")
            gr.Plot(value=heatmap_fig)

            gr.Markdown("### Feature Distribution by Quality Score")
            feature_select = gr.Dropdown(
                choices=FEATURE_COLS, value="alcohol",
                label="Select Feature"
            )
            box_plot = gr.Plot()
            feature_select.change(fn=update_boxplot, inputs=feature_select, outputs=box_plot)

        # Tab 3 — Model Performance
        with gr.Tab("Model Performance"):
            gr.Markdown(
                """
                ### Evaluation on 20% hold-out test set
                - **Score Acc / F1**: Multiclass quality score prediction (3-9)
                - **Binary Acc / F1 / AUC**: Standard vs Premium classification
                """
            )
            gr.HTML(make_metrics_html(metrics))
            gr.Markdown("### Confusion Matrices — Quality Score")
            gr.Plot(value=cm_fig)
            gr.Markdown("### ROC Curves — Binary Classification")
            gr.Plot(value=roc_fig)

        # Tab 4 — Feature Importance
        with gr.Tab("Feature Importance"):
            gr.Markdown("### Feature Importance from Tree-based Models (Quality Score Task)")
            gr.Plot(value=imp_fig)

        # Tab 5 — Dataset Info
        with gr.Tab("Dataset Info"):
            gr.Markdown(
                f"""
                ### UCI Wine Quality Dataset
                | Property | Value |
                |---|---|
                | Source | [UCI ML Repository](https://archive.ics.uci.edu/dataset/186/wine+quality) |
                | Red wine samples | {len(data['df_red']):,} |
                | White wine samples | {len(data['df_white']):,} |
                | Total samples | {len(df_raw):,} |
                | Features | 11 physicochemical + wine type |
                | Quality scores | 3 to 9 (integer) |
                | Binary threshold | >= 6 = Premium, <= 5 = Standard |
                | Train / Test split | 80% / 20% stratified |
                | Scaling | StandardScaler |

                ### Features
                | Feature | Unit | Description |
                |---|---|---|
                | Fixed Acidity | g/L | Non-volatile acids (tartaric) |
                | Volatile Acidity | g/L | Acetic acid — causes vinegar taste at high levels |
                | Citric Acid | g/L | Adds freshness and flavor |
                | Residual Sugar | g/L | Sugar remaining after fermentation |
                | Chlorides | g/L | Salt content |
                | Free Sulfur Dioxide | mg/L | Prevents microbial growth and oxidation |
                | Total Sulfur Dioxide | mg/L | Total SO2 (free + bound) |
                | Density | g/cm3 | Related to alcohol and sugar content |
                | pH | — | Acidity on a 0-14 scale |
                | Sulphates | g/L | Additive contributing to SO2 levels |
                | Alcohol | % vol | Percentage of alcohol by volume |
                | Wine Type | — | 0 = Red, 1 = White |
                """
            )

    return app
