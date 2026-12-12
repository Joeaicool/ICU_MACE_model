from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from prediction import FEATURES, META, MODEL_META, load_model, score, standardize

# Observed 5th and 95th percentiles in the locked development training split.
FIELDS = {
    "Temperature": ("Temperature (°C)", 0.1, 36.0, 39.4),
    "AST": ("Aspartate aminotransferase (U/L)", 1.0, 12.0, 311.55),
    "hs-cTn_URL_ratio": ("High-sensitivity troponin (× URL)", 0.01, 0.7589285714, 53.3041428571),
    "ALP": ("Alkaline phosphatase (U/L)", 1.0, 48.0, 345.65),
    "Uric Acid": ("Uric acid (µmol/L)", 1.0, 153.0, 752.0),
}
RATIO_HELP = (
    "Divide the measured high-sensitivity cardiac troponin by the assay’s "
    "99th-percentile upper reference limit (URL), using the same unit for both. "
    "For example, 28 ng/L divided by 14 ng/L gives an input of 2."
)


def show_explanation(frame, model_name, raw_probability):
    standardized = standardize(frame)
    model = load_model(model_name)
    if model_name == "LR":
        center = np.asarray(MODEL_META["LR"]["shap_background_mean"])
        coefficients = model.coef_[0]
        contributions = (standardized[0] - center) * coefficients
        base = float(model.intercept_[0] + center @ coefficients)
        target = float(model.decision_function(standardized)[0])
        axis_title = "Model output (log-odds)"
        explanation_note = "Each contribution measures a change in log-odds relative to the training mean."
    else:
        import shap

        explanation = shap.TreeExplainer(model)(standardized)
        contributions = explanation.values[0, :, 1]
        base = float(explanation.base_values[0, 1])
        target = raw_probability
        axis_title = "Uncalibrated forest probability"
        explanation_note = "Contributions describe the model’s behavior before the sigmoid calibration step."
    if not np.isclose(base + contributions.sum(), target):
        raise ValueError("The feature contributions did not reproduce the model output.")

    chart = go.Figure(go.Waterfall(
        orientation="h",
        y=["Baseline", *FEATURES, "Model output"],
        x=[base, *contributions, 0],
        measure=["absolute", *(["relative"] * len(FEATURES)), "total"],
        hovertemplate="%{y} · %{x:.4f}<extra></extra>",
    ))
    chart.update_layout(xaxis_title=axis_title, showlegend=False,
                        height=350, margin=dict(l=5, r=10, t=10, b=10))
    chart.update_yaxes(autorange="reversed")
    st.plotly_chart(chart, width="stretch")
    ranking = pd.DataFrame({
        "Predictor": FEATURES, "Entered value": frame.iloc[0].to_numpy(),
        "SHAP contribution": contributions,
    }).sort_values("SHAP contribution", key=lambda s: s.abs(), ascending=False)
    st.dataframe(ranking, hide_index=True)
    st.caption(f"Baseline {base:.4f} · Model output {target:.4f}. {explanation_note}")


def show_result(frame, model_name):
    raw, probability, label = score(frame, model_name)
    threshold = MODEL_META[model_name]["threshold"]
    p = float(probability[0])
    outside = [name for name in FEATURES if not FIELDS[name][2] <= frame.at[0, name] <= FIELDS[name][3]]
    if outside:
        st.warning("Check the units for " + ", ".join(outside) + ". "
                   "These values fall outside the central 90% of observed training measurements.")

    st.subheader(f"{model_name} prediction")
    left, right = st.columns(2)
    left.metric("MACE probability" if model_name == "LR" else "Calibrated MACE probability", f"{p:.4%}")
    right.metric("Model classification", "Positive" if label[0] else "Negative")
    st.caption(f"The training study classified scores at or above {threshold:.4%} as positive. "
               "Clinical use of this threshold requires separate validation.")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".2f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#236489"},
               "threshold": {"line": {"color": "#ae4729", "width": 4}, "value": threshold * 100}},
    ))
    gauge.update_layout(height=210, margin=dict(l=35, r=35, t=15, b=15))
    st.plotly_chart(gauge, width="stretch")
    with st.expander("Check the model inputs"):
        st.dataframe(pd.DataFrame({
            "Predictor": FEATURES, "Entered value": frame.iloc[0].to_numpy(),
            "Training mean": META["mean"], "Training scale": META["scale"],
            "Standardized value": standardize(frame)[0],
        }), hide_index=True)

    st.subheader("How the five measurements contributed")
    try:
        show_explanation(frame, model_name, raw[0])
    except (ImportError, ValueError, RuntimeError) as exc:
        st.warning(f"Feature explanations are unavailable. {exc}")


def main():
    st.set_page_config(page_title="ICU MACE risk calculator", layout="centered")
    st.title("ICU MACE risk calculator")
    st.write("Estimate the probability of a major adverse cardiovascular event (MACE) "
             "in ICU patients with sepsis. For research use.")
    st.sidebar.header("Model")
    options = {"RF_PSO": "Random forest (RF_PSO)", "LR": "Logistic regression (LR)"}
    model_name = st.sidebar.radio("Prediction model", options.keys(), format_func=options.get)
    if model_name == "RF_PSO":
        st.sidebar.caption("Particle swarm optimization. Selected by nested cross-validation in the "
                           "training cohort. The forest score uses the training-fitted sigmoid calibration.")
    else:
        st.sidebar.caption("Ridge logistic regression. The study uses the fitted model probability "
                           "directly with the threshold selected in the training cohort.")

    st.subheader("Patient measurements")
    st.write("Enter all five measured values. " + RATIO_HELP)
    with st.form("measurements"):
        cols = st.columns(2)
        values = {}
        for i, name in enumerate(FEATURES):
            label, step, low, high = FIELDS[name]
            values[name] = cols[i % 2].number_input(
                label, value=None, min_value=0.0, step=step, format="%.6f",
                help=f"Observed training range (5th–95th percentile) {low:.3g}–{high:.3g}.",
            )
        submitted = st.form_submit_button("Calculate MACE probability", type="primary")
    if submitted:
        if any(v is None for v in values.values()):
            st.session_state.pop("last_measurements", None)
            st.error("Enter all five measured values to calculate a score.")
        else:
            st.session_state["last_measurements"] = values
    if "last_measurements" in st.session_state:
        try:
            show_result(pd.DataFrame([st.session_state["last_measurements"]], columns=FEATURES), model_name)
        except ValueError as exc:
            st.error(str(exc))
    st.divider()
    st.caption("Yifan Sun, M.D., Ph.D. · Guigang City People's Hospital, Guangxi, China")
    _, center, _ = st.columns([2, 1, 2])
    center.image(str(Path(__file__).with_name("images.jpeg")), width=150)


if __name__ == "__main__":
    main()
