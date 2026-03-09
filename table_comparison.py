import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Wamo Model Benchmark", layout="wide")

st.markdown("""
<style>
    body, .stApp { background-color: #0a0f1e; color: #e2e8f0; }
    h1, h2, h3 { color: #f1f5f9; }
    .metric-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .best-label { color: #34d399; font-weight: 700; font-size: 15px; }
    .note-label { color: #64748b; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Data ──────────────────────────────────────────────────────────────────────
metrics = {
    "CHL-A": {
        "RMSE": {"RF": 1.0236, "RF-HPO": 1.0117, "Ridge": None, "KNN": None,  "SVR": None},
        "MAE":  {"RF": 0.7642, "RF-HPO": 0.8225, "Ridge": None, "KNN": None,  "SVR": None},
        "R2":   {"RF": 0.2452, "RF-HPO": 0.2626, "Ridge": 0.6647, "KNN": 0.2419, "SVR": 0.2978},
    },
    "TURBIDITY": {
        "RMSE": {"RF": 1.0295, "RF-HPO": 1.6711, "Ridge": None, "KNN": None,  "SVR": None},
        "MAE":  {"RF": 0.7181, "RF-HPO": 1.3952, "Ridge": None, "KNN": None,  "SVR": None},
        "R2":   {"RF": 0.7292, "RF-HPO": 0.2864, "Ridge": 0.6828, "KNN": 0.4744, "SVR": 0.6612},
    },
    "DISSOLVED OXYGEN": {
        "RMSE": {"RF": 1.9658, "RF-HPO": 2.0940, "Ridge": None, "KNN": None,  "SVR": None},
        "MAE":  {"RF": 1.4924, "RF-HPO": 1.6071, "Ridge": None, "KNN": None,  "SVR": None},
        "R2":   {"RF": 0.6678, "RF-HPO": 0.6230, "Ridge": 0.7081, "KNN": 0.4912, "SVR": 0.5457},
    },
    "PH": {
        "RMSE": {"RF": 0.0934, "RF-HPO": 0.0769, "Ridge": None, "KNN": None,  "SVR": None},
        "MAE":  {"RF": 0.0730, "RF-HPO": 0.0602, "Ridge": None, "KNN": None,  "SVR": None},
        "R2":   {"RF": 0.3070, "RF-HPO": 0.5301, "Ridge": 0.5723, "KNN": 0.1855, "SVR": 0.0917},
    },
}

summary = {
    "CHL-A":            ("Ridge  0.6647", "Linear wins on this target"),
    "TURBIDITY":        ("RF  0.7292",    "RF outperforms all"),
    "DISSOLVED OXYGEN": ("Ridge  0.7081", "Linear still competitive"),
    "PH":               ("Ridge  0.5723", "RF-HPO close at 0.5301"),
}

MODELS = ["RF", "RF-HPO", "Ridge", "KNN", "SVR"]
MODEL_LABELS = {
    "RF":     "Random Forest",
    "RF-HPO": "RF + HPO",
    "Ridge":  "Ridge (Linear)",
    "KNN":    "K-Nearest Neighbors",
    "SVR":    "Support Vector Regressor",
}

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🌊 Wamo Forecasting Pipeline")
st.markdown("### Model Benchmark — September Evaluation")
st.caption("RF · RF-HPO · Ridge · KNN · SVR across 4 water quality targets")
st.divider()

# ── Target selector ───────────────────────────────────────────────────────────
target = st.radio("Select Target Variable", list(metrics.keys()), horizontal=True)
st.divider()

# ── Build DataFrame ───────────────────────────────────────────────────────────
rows = []
for model in MODELS:
    rmse = metrics[target]["RMSE"][model]
    mae  = metrics[target]["MAE"][model]
    r2   = metrics[target]["R2"][model]
    rows.append({
        "Model":      model,
        "Full Name":  MODEL_LABELS[model],
        "RMSE ↓":     rmse,
        "MAE ↓":      mae,
        "R² ↑":       r2,
    })

df = pd.DataFrame(rows)

# ── Style without matplotlib ──────────────────────────────────────────────────
def style_row(row):
    styles = [""] * len(row)
    return styles

def color_r2(val):
    if pd.isna(val):
        return "color: #475569"
    if val >= 0.65:
        return "background-color: #14532d; color: #86efac; font-weight: 600"
    elif val >= 0.45:
        return "background-color: #713f12; color: #fde68a; font-weight: 600"
    else:
        return "background-color: #450a0a; color: #fca5a5; font-weight: 600"

def color_rmse_mae(val):
    if pd.isna(val):
        return "color: #334155"
    return "color: #94a3b8"

def highlight_best_rmse(s):
    valid = s.dropna()
    if valid.empty:
        return [""] * len(s)
    best = valid.min()
    return ["background-color: #14532d; color: #86efac; font-weight: 700"
            if (v == best and pd.notna(v)) else "" for v in s]

def highlight_best_r2(s):
    valid = s.dropna()
    if valid.empty:
        return [""] * len(s)
    best = valid.max()
    return ["border: 2px solid #38bdf8"
            if (v == best and pd.notna(v)) else "" for v in s]

styled = (
    df.style
    .applymap(color_r2,       subset=["R² ↑"])
    .applymap(color_rmse_mae, subset=["RMSE ↓", "MAE ↓"])
    .apply(highlight_best_rmse, subset=["RMSE ↓"])
    .apply(highlight_best_rmse, subset=["MAE ↓"])
    .format({
        "RMSE ↓": lambda x: f"{x:.4f}" if pd.notna(x) else "—",
        "MAE ↓":  lambda x: f"{x:.4f}" if pd.notna(x) else "—",
        "R² ↑":   lambda x: f"{x:.4f}" if pd.notna(x) else "—",
    })
    .set_properties(**{
        "background-color": "#0f172a",
        "color":            "#e2e8f0",
        "border":           "1px solid #1e293b",
        "font-size":        "14px",
    })
    .set_table_styles([{
        "selector": "th",
        "props": [
            ("background-color", "#0d1117"),
            ("color",            "#94a3b8"),
            ("font-size",        "12px"),
            ("text-transform",   "uppercase"),
            ("letter-spacing",   "0.08em"),
            ("border-bottom",    "2px solid #1e293b"),
            ("padding",          "10px 14px"),
        ]
    }, {
        "selector": "td",
        "props": [("padding", "10px 14px")]
    }])
)

st.dataframe(styled, use_container_width=True, hide_index=True)

# ── Legend ────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.markdown("🥇 **Green cell** = Best RMSE/MAE")
c2.markdown("🟢 **R² ≥ 0.65** = Good")
c3.markdown("🟡 **R² ≥ 0.45** = Moderate")
c4.markdown("🔴 **R² < 0.45** = Weak")

st.divider()

# ── Summary cards ─────────────────────────────────────────────────────────────
st.markdown("#### 🏆 Best R² per Target")
cols = st.columns(4)
for col, (t_name, (val, note)) in zip(cols, summary.items()):
    with col:
        border = "border: 1px solid #38bdf8;" if t_name == target else "border: 1px solid #1e293b;"
        st.markdown(f"""
        <div class="metric-card" style="{border}">
            <div style="font-size:10px;color:#475569;text-transform:uppercase;
                        letter-spacing:0.1em;margin-bottom:4px">{t_name}</div>
            <div class="best-label">{val}</div>
            <div class="note-label">{note}</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── All-targets R² heatmap (NO matplotlib) ────────────────────────────────────
with st.expander("📊 View R² Across ALL Targets"):
    all_rows = []
    for t_name, t_data in metrics.items():
        for model in MODELS:
            all_rows.append({
                "Model":  model,
                "Target": t_name,
                "R²":     t_data["R2"][model],
            })
    df_all = pd.DataFrame(all_rows).pivot(index="Model", columns="Target", values="R²")

    def color_cell(val):
        if pd.isna(val):
            return "color: #334155"
        if val >= 0.65:
            return "background-color: #14532d; color: #86efac; font-weight: 600"
        elif val >= 0.45:
            return "background-color: #713f12; color: #fde68a; font-weight: 600"
        else:
            return "background-color: #450a0a; color: #fca5a5; font-weight: 600"

    st.dataframe(
        df_all.style
        .applymap(color_cell)
        .format(lambda x: f"{x:.4f}" if pd.notna(x) else "—"),
        use_container_width=True
    )
    st.caption("🟢 R² ≥ 0.65 Good  ·  🟡 R² ≥ 0.45 Moderate  ·  🔴 R² < 0.45 Weak")