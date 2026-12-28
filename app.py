"""OCAD-TT panel (v0). Run: python -m streamlit run app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

from src.ocad_tt.evaluate import fpr, violation_ratio
from src.ocad_tt.models import make_model
from src.ocad_tt.thresholds import alert_budget, clean_reference, percentile_threshold, robust_mad
from src.theory_bound import fpr_upper_bound

N_FEATURES, N_VAL = 10, 50000
FEATURES = [f"demo_feature_{i:02d}" for i in range(1, N_FEATURES + 1)]
DIRECT, BUDGET, MAD, CLEAN = (
    "(a) Direct transfer",
    "(b) Alert budget",
    "(c) Median + k × MAD",
    "(d) Clean reference (*)",
)

st.set_page_config(page_title="OCAD-TT panel", layout="wide")
DATA = Path(__file__).parent / "data" / "panel_data.npz"  # written by src/ocad_tt/export_panel.py
REAL = DATA.exists()
DATA_MTIME = DATA.stat().st_mtime if REAL else 0.0
if REAL:
    with np.load(DATA) as d:
        FEATURES = [str(c) for c in d["features"]]


def normals(rng, n, shift=0.0, scale=1.0):
    return rng.normal(shift, scale, (n, N_FEATURES))


def binary_metrics(y_true, y_pred):
    """Compute recall, precision, and F1 from binary ground-truth and prediction arrays."""
    y_t = np.asarray(y_true, dtype=bool)
    y_p = np.asarray(y_pred, dtype=bool)
    tp = int((y_t & y_p).sum())
    fp = int((~y_t & y_p).sum())
    fn = int((y_t & ~y_p).sum())
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1_val = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return rec, prec, f1_val


@st.cache_resource(show_spinner="Training the detector...")
def train(name, seed, data_mtime):
    del data_mtime  # used only to invalidate cache if panel_data.npz is regenerated
    rng = np.random.default_rng(seed)
    if REAL:
        with np.load(DATA) as d:
            x_train, x_val = d["train"], d["val"]
    else:
        x_train, x_val = normals(rng, 20000), normals(rng, N_VAL)
    model = make_model(name, seed=seed).fit(x_train)
    return model, model.score(x_val)


@st.cache_data(show_spinner="Scoring target flows...")
def target(name, seed, n, attack_rate, direction, data_mtime):
    """Build separate calibration and test sets from NF-v3 data (or synthetic demo data)."""
    model, _ = train(name, seed, data_mtime)
    out = []
    for part, size in ((1, n), (2, 10000)):
        rng = np.random.default_rng([seed, part])
        n_att = int(round(size * attack_rate))
        if REAL:
            with np.load(DATA) as d:
                picked = []
                for kind, k in (("normal", size - n_att), ("attack", n_att)):
                    pool = d[("cal_" if part == 1 else "test_") + kind]
                    if k > len(pool):
                        st.error(
                            f"Not enough {kind} flows for this setting ({k} requested, {len(pool)} available). "
                            "Lower the attack rate or n."
                        )
                        st.stop()
                    picked.append(pool[rng.choice(len(pool), k, replace=False)])
            X = np.vstack(picked)
        else:
            X = np.vstack([
                normals(rng, size - n_att, 0.3 if direction.startswith("UNSW") else -0.4, 1.15),
                normals(rng, n_att, 2.5, 1.5),
            ])
        y = np.r_[np.zeros(size - n_att, int), np.ones(n_att, int)]
        out += [model.score(X), y]
    return out + [X]  # last X = test flows


st.markdown(
    "<div style='background:#17325c;color:#fff;padding:14px 18px;border-radius:8px;display:flex;"
    "justify-content:space-between;flex-wrap:wrap'><b>OCAD-TT | Cross-Network Threshold Transfer Panel</b>"
    "<span>● Mode: Offline replay (" + ("NF-v3 data" if REAL else "demo data") + ")</span></div>",
    unsafe_allow_html=True,
)
if not REAL:
    st.caption("All flows are randomly generated. These numbers are not research results.")

with st.sidebar:
    st.header("Scenario controls")
    direction = st.selectbox("Transfer direction", ["UNSW → CIC"] if REAL else ["UNSW → CIC", "CIC → UNSW"])
    label = st.radio("Model", ["Isolation Forest", "Autoencoder"])
    alpha = st.selectbox("Target FPR (α)", [0.001, 0.01, 0.05], format_func=lambda a: f"{a:.1%}")
    p = st.selectbox("Attack rate (p)", list(range(11)), index=1, format_func=lambda v: f"{v}.0%") / 100
    n = st.selectbox("Calibration size (n)", [1000, 10000, 100000], index=1, format_func=lambda v: f"{v:,}")
    seed = int(st.number_input("Random seed", 0, 9999, 42))

name = "iforest" if label == "Isolation Forest" else "autoencoder"

# Clear previously inspected flow index when scenario settings change
scenario_key = (name, seed, n, p, direction, DATA_MTIME)
if st.session_state.get("_scenario_key") != scenario_key:
    st.session_state["_scenario_key"] = scenario_key
    st.session_state.pop("flow", None)

try:
    model, val = train(name, seed, DATA_MTIME)
except ImportError:
    st.error("The autoencoder needs PyTorch. Choose Isolation Forest, or install torch.")
    st.stop()
cal, cal_y, test, test_y, X_test = target(name, seed, n, p, direction, DATA_MTIME)

thresholds = {DIRECT: percentile_threshold(val, alpha), BUDGET: alert_budget(cal, alpha)}
try:
    thresholds[MAD] = robust_mad(cal, alpha)
except ValueError:
    st.warning("Median + MAD cannot be used here because MAD is 0.")
thresholds[CLEAN] = clean_reference(cal, cal_y, alpha)
sorted_val = np.sort(val)


def rank(scores):
    """0-100 percentile rank among source normal validation scores."""
    return 100 * np.searchsorted(sorted_val, scores, side="right") / len(sorted_val)


VIEWS = ["Method Comparison", "Alarm List", "TreeSHAP"]


def go(view, flow=None):
    st.session_state.view = view
    if flow is not None:
        st.session_state.flow = flow


st.session_state.setdefault("view", VIEWS[0])
view = st.radio("View", VIEWS, key="view", horizontal=True, label_visibility="collapsed")
ranks = rank(test)
triggered = lambda i: ", ".join(m[:3] for m, t in thresholds.items() if test[i] > t)

if view == VIEWS[0]:
    st.subheader("View 1: Four-method threshold comparison")
    bound = fpr_upper_bound(alpha, len(val))
    st.info(f"Theoretical 95% bound: {bound:.3%} ({bound / alpha:.2f}× alpha). Valid only without distribution shift.")
    has_attacks = bool((test_y == 1).any())
    rows = []
    for method, thr in thresholds.items():
        pred = test > thr
        rate = fpr(test[test_y == 0], thr)
        ratio = violation_ratio(rate, alpha)
        if has_attacks:
            rec, prec, f1_val = binary_metrics(test_y, pred)
            rec_s, prec_s, f1_s = f"{100 * rec:.1f}%", f"{100 * prec:.1f}%", f"{f1_val:.3f}"
        else:
            rec_s = prec_s = f1_s = "—"
        status = "Supervised benchmark" if method == CLEAN else (
            "✓ Within budget" if ratio <= 3 else "✗ Broken > 3×"
        )
        rows.append({
            "Method": method,
            "Thresh. (0–100)": f"{rank(thr):.2f}",
            "Alarms (#)": int(pred.sum()),
            "FPR (%)": f"{100 * rate:.2f}%",
            "Viol. ratio": f"{ratio:.1f}×",
            "Recall (%)": rec_s,
            "Precision (%)": prec_s,
            "F1": f1_s,
            "Status": status,
        })
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            "(*) Clean reference uses target normal labels (benchmark). Test set: 10,000 flows. "
            "Status reflects FPR budget only; check Recall/Precision/F1 for missed attacks."
        )
    with right:
        st.markdown("**Score distribution (normal vs. attack flows)**")
        parts = []
        for cls, v in (("Normal flows", 0), ("Attack flows", 1)):
            if (test_y == v).any():
                d, e = np.histogram(ranks[test_y == v], bins=50, range=(0, 100), density=True)
                parts.append(pd.DataFrame({"x": e[:-1], "x2": e[1:], "Density": d, "zero": 0, "Flows": cls}))
        bars = alt.Chart(pd.concat(parts)).mark_bar(opacity=0.55).encode(
            x=alt.X("x:Q", title="Normalized anomaly score (0–100)"),
            x2="x2:Q",
            y="Density:Q",
            y2="zero:Q",
            color=alt.Color(
                "Flows:N",
                scale=alt.Scale(domain=["Normal flows", "Attack flows"], range=["#0072B2", "#E69F00"]),
                legend=alt.Legend(orient="bottom"),
            ),
        )
        lines = alt.Chart(
            pd.DataFrame({"Threshold": list(thresholds), "x": [float(rank(t)) for t in thresholds.values()]})
        ).mark_rule(strokeWidth=2).encode(
            x="x:Q",
            strokeDash=alt.StrokeDash("Threshold:N", legend=alt.Legend(orient="bottom", columns=1)),
            tooltip=["Threshold", "x"],
        )
        st.altair_chart(bars + lines)

elif view == VIEWS[1]:
    st.subheader("Exploratory label-free indicators (no target labels used)")
    moved = np.mean(cal > thresholds[DIRECT])
    D = ks_2samp(val, cal).statistic
    left, right = st.columns(2)
    left.metric("Moved-threshold alarm rate", f"{moved:.2%}")
    right.metric("KS statistic (D)", f"{D:.2f}")
    if moved > 3 * alpha:
        right.markdown(":red[**Shift alert** (alarm rate is above 3× α)]")
    left, mid, right = st.columns([2, 2, 1], vertical_alignment="bottom")
    method = left.selectbox("Filter by method", ["All methods", *thresholds])
    min_rank = mid.number_input("Min normalized score", 0.0, 100.0, 0.0, 0.1)
    cut = min(thresholds.values()) if method == "All methods" else thresholds[method]
    keep = np.flatnonzero((test > cut) & (ranks >= min_rank))
    keep = keep[np.argsort(-test[keep])]
    table = pd.DataFrame({
        "Flow ID": keep,
        "Norm. score": ranks[keep].round(2),
        "Raw score": test[keep].round(3),
        "Triggered methods": [triggered(i) for i in keep],
    })
    right.download_button("Export", table.to_csv(index=False), "alarms.csv")
    st.caption(
        f"{len(keep)} flows, highest 10 shown. Export saves all of them. Scores are ranks, not attack probabilities."
    )
    widths = [1, 1.3, 1, 2, 1.3]
    for col, title in zip(st.columns(widths), [*table.columns, "Action"]):
        col.markdown(f"**{title}**")
    for row in table.head(10).itertuples(index=False):
        c = st.columns(widths)
        c[0].write(f"#{row[0]:05d}")
        c[1].write(f"{row[1]:.2f} / 100")
        c[2].write(f"{row[2]:.3f}")
        c[3].write(row[3])
        c[4].button("Inspect SHAP", key=f"f{row[0]}", on_click=go, args=(VIEWS[2], int(row[0])))

else:
    i = st.session_state.get("flow", int(np.argmax(test)))
    if not (0 <= i < len(test)):
        i = int(np.argmax(test))
    st.subheader(f"View 3: TreeSHAP alarm explanation, flow #{i:05d}")
    st.info(f"Normalized score: {ranks[i]:.2f} / 100 | Triggered: {triggered(i) or 'none'}")
    if name != "iforest":
        st.warning("TreeSHAP works only with Isolation Forest. Change the model in the sidebar.")
    else:
        try:
            import shap

            x = model.scaler.transform(X_test[i:i + 1])
            # SHAP explains path length (higher = more normal), so the sign is flipped
            values = -np.asarray(shap.TreeExplainer(model.model).shap_values(x)).reshape(-1)
            df = pd.DataFrame({"Feature": FEATURES, "SHAP": values, "Value": X_test[i]})
            df = df.reindex(df.SHAP.abs().sort_values(ascending=False).index).head(5)
            left, right = st.columns([2, 1])
            left.altair_chart(alt.Chart(df).mark_bar().encode(
                x=alt.X("SHAP:Q", title="SHAP value (positive = more anomalous)"),
                y=alt.Y("Feature:N", sort=None, title=None),
                color=alt.condition("datum.SHAP > 0", alt.value("#0072B2"), alt.value("#E69F00")),
                tooltip=["Feature", "SHAP", "Value"],
            ))
            up = df[df.SHAP > 0].Feature.head(2).tolist()
            right.markdown("**Interpretation**")
            right.write(
                f"{' and '.join(up)} push this flow furthest towards anomalous."
                if up
                else "None of the top features pushes this flow towards anomalous."
            )
            with st.expander("All feature values"):
                st.dataframe(pd.DataFrame({"Feature": FEATURES, "Value": X_test[i]}), hide_index=True)
        except ImportError:
            st.error("This view needs SHAP. Install it with: python -m pip install shap")
    st.button("← Back to Alarm List", on_click=go, args=(VIEWS[1],))