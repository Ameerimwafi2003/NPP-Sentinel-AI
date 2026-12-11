"""NPP Sentinel AI — calm, presentation-focused PCTRAN simulation dashboard.

Run from the project directory with:
    python -m streamlit run app.py

Requires the advanced model artifacts saved by 03_Advanced_Model_Experiments.ipynb.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "prepared_data"
RESULTS_DIR = BASE_DIR / "results"
# Muted stone / slate / clay palette: designed for readable projection.
PAGE_BG = "#ECEAE6"
PANEL = "#F7F6F2"
TEAL = "#607C82"      # muted slate for primary trends
AMBER = "#B48762"     # warm clay for comparison
RED = "#A8625B"       # restrained fault emphasis
TEXT = "#27323A"
MUTED = "#677078"
GRID = "#DEDCD6"

st.set_page_config(
    page_title="NPP Sentinel AI | Simulation Control Room",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {font-family:'DM Sans',Arial,sans-serif;}
    .stApp, [data-testid="stAppViewContainer"] {background:#ECEAE6;color:#27323A;}
    [data-testid="stSidebar"] {background:#E4E2DD;border-right:1px solid #D3D0C9;}
    [data-testid="stHeader"] {background:rgba(236,234,230,.94);}
    .block-container {max-width:1230px;padding-top:1rem;padding-bottom:1.6rem;}
    h1,h2,h3,h4 {letter-spacing:-.02em;color:#27323A !important;}
    h3 {margin-top:.6rem !important;}
    p,li {color:#414B52;}
    [data-testid="stMetric"] {background:#F7F6F2;border:1px solid #D5D3CE;
       border-radius:12px;padding:13px 15px;box-shadow:none;}
    [data-testid="stMetricLabel"] {color:#667078;}
    [data-testid="stMetricValue"] {color:#27323A;}
    div[data-testid="stAlert"] {border-radius:10px;}
    div[data-testid="stTabs"] button {font-weight:600;}
    div[data-testid="stExpander"] {background:#F3F1EC;border:1px solid #D9D5CE;border-radius:10px;}
    div[data-testid="stPlotlyChart"] {border-radius:10px;overflow:hidden;}
    div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {background:#795B50 !important;
        border-color:#795B50 !important;color:#FFFFFF !important;box-shadow:none !important;}
    div.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {background:#6A5148 !important;}
    div.stButton > button:not([kind="primary"]) {background:#F7F6F2;border-color:#C7C5BF;color:#27323A;}
    .hero {border:1px solid #D4D1CA;border-radius:13px;padding:15px 20px;
           background:linear-gradient(100deg,#F6F5F0 20%,#E5E9E6 100%);margin-bottom:10px;}
    .eyebrow {color:#74675C;font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;}
    .hero-title {font-size:1.65rem;letter-spacing:-.04em;font-weight:700;color:#27323A;margin:3px 0 4px;}
    .subtle {color:#58636B;font-size:.89rem;}
    .pill {display:inline-block;padding:3px 8px;border:1px solid #CBCBC4;
           border-radius:9px;color:#65716D;font-size:10px;margin-top:8px;}
    .status-panel {padding:15px 19px;background:#F7F6F2;border:1px solid #D4D1CA;
                   border-left:4px solid #698174;border-radius:11px;margin:10px 0 13px;}
    .status-panel.fault {border-left-color:#A8625B;}
    .status-label {font-size:11px;color:#687179;letter-spacing:.06em;font-weight:700;text-transform:uppercase;}
    .status-title {font-size:1.48rem;font-weight:700;line-height:1.35;color:#27323A;margin:3px 0;}
    .status-explain {color:#566269;font-size:.87rem;}
    .quick-help {border-left:3px solid #8A8C82;padding-left:11px;color:#566269;
                 font-size:.86rem;margin:4px 0 10px;}
    hr {border-color:#D6D3CD;}
    </style>
    """,
    unsafe_allow_html=True,
)

# Apply one consistent theme to Plotly charts, regardless of the Streamlit UI theme.
# All charts use white paper and plotting areas, dark text and light gridlines.
LIGHT_CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor=PANEL,
    plot_bgcolor=PANEL,
    font=dict(family="DM Sans, Arial, sans-serif", color=TEXT, size=12),
    title_font=dict(color=TEXT),
    legend=dict(font=dict(color=TEXT), bgcolor="rgba(255,255,255,0)"),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
    margin=dict(l=15, r=15, t=18, b=13),
)


def style_chart(fig, height=360):
    fig.update_layout(**LIGHT_CHART_LAYOUT)
    fig.update_layout(height=height, title_text="")
    return fig


# -----------------------------------------------------------------------------
# Artifact loading: use the newer revised dataset for normal exploration.
# The original dataset is only needed for the three excluded stress scenarios.
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def load_joblib(path: str):
    return joblib.load(path)


if nn is not None:
    class NuclearAutoencoder(nn.Module):
        """Same architecture used in the advanced experiment notebook."""

        def __init__(self, input_dim: int = 96):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16),
            )
            self.decoder = nn.Sequential(
                nn.Linear(16, 32), nn.ReLU(),
                nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, input_dim),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))
else:
    NuclearAutoencoder = None


@st.cache_resource(show_spinner=False)
def load_autoencoder(weights_path: str, input_dim: int):
    if torch is None or NuclearAutoencoder is None:
        raise RuntimeError("PyTorch is not installed. Install torch to use Autoencoder predictions.")
    net = NuclearAutoencoder(input_dim=input_dim)
    # Load only your own trusted model files; never accept uploaded weights from strangers.
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")
    net.load_state_dict(state)
    net.eval()
    return net


REQUIRED = {
    "Revised simulation dataset": DATA_DIR / "npp_revised.csv",
    "Advanced Random Forest": MODEL_DIR / "advanced_random_forest.pkl",
    "Advanced XGBoost": MODEL_DIR / "advanced_xgboost.pkl",
    "Advanced Autoencoder": MODEL_DIR / "advanced_autoencoder.pth",
    "Autoencoder scaler": MODEL_DIR / "advanced_autoencoder_robust_scaler.pkl",
    "Feature names": MODEL_DIR / "advanced_feature_names.pkl",
    "Autoencoder configuration": MODEL_DIR / "advanced_autoencoder_metadata.json",
}
missing = [f"{name}: {path.relative_to(BASE_DIR)}" for name, path in REQUIRED.items() if not path.exists()]
if missing:
    st.error("Some advanced experiment files are missing. Please place this app.py in your project root.")
    st.code("\n".join(missing))
    st.stop()

try:
    df = load_csv(str(REQUIRED["Revised simulation dataset"]))
    rf = load_joblib(str(REQUIRED["Advanced Random Forest"]))
    xgb = load_joblib(str(REQUIRED["Advanced XGBoost"]))
    scaler = load_joblib(str(REQUIRED["Autoencoder scaler"]))
    features = list(load_joblib(str(REQUIRED["Feature names"])))
    ae_config = load_json(str(REQUIRED["Autoencoder configuration"]))
    ae = load_autoencoder(str(REQUIRED["Advanced Autoencoder"]), len(features))
except Exception as exc:
    st.error("Could not load one of the trained artifacts. Ensure you are using files from the same notebook run.")
    st.exception(exc)
    st.stop()

if any(col not in df.columns for col in ["TIME", "Scenario", "Scenario_ID", "Label", *features]):
    st.error("The revised CSV columns do not match the trained model feature list.")
    st.stop()

# Experimental pipeline intentionally fits the log/robust transformation on training data.
# Reproduce its order EXACTLY at inference time.
clip_limit = float(ae_config["clip_limit"])
ae_threshold = float(ae_config["threshold"])


def signed_log_transform(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def ae_errors(feature_frame: pd.DataFrame) -> np.ndarray:
    values = feature_frame[features].to_numpy(dtype=np.float64)
    transformed = signed_log_transform(values)
    transformed = scaler.transform(transformed)
    transformed = np.clip(transformed, -clip_limit, clip_limit).astype(np.float32)
    with torch.no_grad():
        reconstructed = ae(torch.from_numpy(transformed)).numpy()
    return np.mean((transformed - reconstructed) ** 2, axis=1)


def predict_batch(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[features]
    fault_score = xgb.predict_proba(x)[:, 1]
    anomalies = ae_errors(x)
    return pd.DataFrame({
        "RF": rf.predict(x).astype(int),
        "XGBoost": xgb.predict(x).astype(int),
        "Autoencoder": (anomalies > ae_threshold).astype(int),
        "XGB_Score": fault_score,
        "AE_Error": anomalies,
    }, index=frame.index)


@st.cache_data(show_spinner=False)
def load_comparison(path: str):
    return pd.read_csv(path)


# -----------------------------------------------------------------------------
# Simple two-tab interface. Predictions above are unchanged from the source app.
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine Learning · Nuclear Plant Simulation</div>
      <div class="hero-title">⚛️ NPP SENTINEL AI</div>
      <div class="subtle">Explore recorded sensor data and compare three fault-detection models.</div>
      <div class="pill">EDUCATIONAL REPLAY · NOT LIVE PLANT MONITORING</div>
    </div>
    """, unsafe_allow_html=True,
)

scenarios = (
    df[["Scenario_ID", "Scenario"]]
    .drop_duplicates()
    .sort_values("Scenario_ID")
    .reset_index(drop=True)
)
scenario_lookup = {int(r.Scenario_ID): str(r.Scenario) for r in scenarios.itertuples()}

# Preserve the five educational presentation stages from the original dashboard.
GUIDED_STAGES = [
    {
        "name": "1 · Normal Operation", "scenario": 0, "record": 227,
        "sensor": "P",
        "goal": "What does normal operation look like?",
        "talk": "Start with normal-operation measurements. All three models inspect the same record; compare their predictions with the recorded dataset label.",
    },
    {
        "name": "2 · Loss of Coolant Accident", "scenario": 1, "record": 300,
        "sensor": "DNBR",
        "goal": "Can the models identify a simulated fault?",
        "talk": "Explore this held-out loss-of-coolant fault scenario. See how sensor readings and model decisions change over recorded simulation time.",
    },
    {
        "name": "3 · Compare Three Models", "scenario": 16, "record": 300,
        "sensor": "WSTB",
        "goal": "Why don't the three models always agree?",
        "talk": "Random Forest had difficulty on this held-out fault scenario, while XGBoost and Autoencoder performed better on the selected test split. Compare their decisions throughout the scenario.",
    },
    {
        "name": "4 · Anomaly Detection", "scenario": 18, "record": 400,
        "sensor": "DWB",
        "goal": "How does the Autoencoder flag unusual readings?",
        "talk": "The Autoencoder learns normal sensor patterns. When reconstruction error exceeds its fixed threshold, the record is flagged as anomalous.",
    },
    {
        "name": "5 · Research & Limitations", "scenario": 0, "record": 227,
        "sensor": "P",
        "goal": "What do the research results actually prove?",
        "talk": "The results come from a limited simulation dataset. One normal run, time correlation, indistinguishable fault traces and sensor sensitivity prevent real-world reliability claims.",
    },
]

if "guided_stage" not in st.session_state:
    st.session_state.guided_stage = 0


def apply_demo_stage(stage_number: int) -> None:
    """Called by widgets before rerun, so it can update other widget keys."""
    stage_number = max(0, min(int(stage_number), len(GUIDED_STAGES) - 1))
    st.session_state.guided_stage = stage_number
    stage = GUIDED_STAGES[stage_number]
    if stage["scenario"] in scenario_lookup:
        st.session_state.scenario_select = stage["scenario"]
    st.session_state.requested_record = stage["record"]
    if stage["sensor"] in features:
        st.session_state.sensor_select = stage["sensor"]


def on_mode_change() -> None:
    if st.session_state.dashboard_mode == "Guided Demo":
        apply_demo_stage(0)


def reset_record_on_scenario_change() -> None:
    st.session_state.simulation_record = 0


st.sidebar.markdown("### Simulator controls")
st.sidebar.radio(
    "Mode",
    ["Explore", "Guided Demo"],
    key="dashboard_mode", on_change=on_mode_change,
    help="Explore any recorded scenario, or follow a five-stage presentation walkthrough.",
)

if "scenario_select" not in st.session_state or st.session_state.scenario_select not in scenario_lookup:
    st.session_state.scenario_select = 0 if 0 in scenario_lookup else next(iter(scenario_lookup))

chosen_id = st.sidebar.selectbox(
    "Scenario",
    options=list(scenario_lookup),
    format_func=lambda sid: f"{int(sid):02d} · {scenario_lookup[sid]}",
    key="scenario_select",
    on_change=reset_record_on_scenario_change,
    help="A scenario is one recorded simulation, such as normal operation or a fault.",
)
selected = (
    df.loc[df["Scenario_ID"] == chosen_id]
    .sort_values("TIME")
    .reset_index(drop=True)
)
if selected.empty:
    st.error("No records are available for this scenario.")
    st.stop()

if "requested_record" in st.session_state:
    st.session_state.simulation_record = min(
        max(0, int(st.session_state.pop("requested_record"))), len(selected) - 1
    )
if "simulation_record" not in st.session_state:
    st.session_state.simulation_record = min(120, len(selected) - 1)
st.session_state.simulation_record = min(
    max(0, int(st.session_state.simulation_record)), len(selected) - 1
)

record_index = st.sidebar.slider(
    "Recorded step",
    min_value=0,
    max_value=len(selected) - 1,
    step=1,
    key="simulation_record",
    help="Every step represents one stored measurement snapshot—not a live sensor update.",
)
row = selected.iloc[record_index]
selected_time = float(row["TIME"])
st.sidebar.caption(f"Record {record_index + 1} of {len(selected)} · Recorded TIME = {selected_time:g}")
st.sidebar.divider()
st.sidebar.caption(
    f"{len(features)} sensor inputs · {len(scenario_lookup)} retained scenarios · educational dataset"
)
st.sidebar.caption("Offline simulation only · No live plant connection")


@st.cache_data(show_spinner=False)
def predictions_for_scenario(scenario_id: int, frame: pd.DataFrame) -> pd.DataFrame:
    # Prediction logic is exactly the same as in the original app.
    return predict_batch(frame)


with st.spinner("Reading the selected scenario..."):
    pred = predictions_for_scenario(chosen_id, selected)
current = pred.iloc[record_index]
actual = int(row["Label"])
model_keys = ["RF", "XGBoost", "Autoencoder"]
model_names = {"RF": "Random Forest", "XGBoost": "XGBoost", "Autoencoder": "Autoencoder"}
model_predictions = {key: int(current[key]) for key in model_keys}
fault_votes = sum(model_predictions.values())
normal_votes = len(model_keys) - fault_votes
majority_fault = fault_votes >= 2
full_agreement = fault_votes in (0, 3)


def prediction_label(value: int) -> str:
    return "FAULT" if value == 1 else "NORMAL"


def selected_time_marker(fig) -> None:
    fig.add_vline(x=selected_time, line_dash="dot", line_color=MUTED, opacity=0.9)


def plot_sensor_trend(sensor: str):
    fig = px.line(
        x=selected["TIME"],
        y=selected[sensor],
        labels={"x": "Recorded simulation TIME", "y": f"{sensor} reading (dataset units)"},
    )
    fig.update_traces(line_color=TEAL)
    selected_time_marker(fig)
    return style_chart(fig, height=270)


def plot_prediction_timeline():
    frame = pd.DataFrame({
        "TIME": selected["TIME"].to_numpy(),
        "Random Forest": pred["RF"].to_numpy(),
        "XGBoost": pred["XGBoost"].to_numpy(),
        "Autoencoder": pred["Autoencoder"].to_numpy(),
    })
    long = frame.melt("TIME", var_name="Model", value_name="Detection")
    fig = px.line(
        long, x="TIME", y="Detection", color="Model", line_shape="hv",
        color_discrete_sequence=[AMBER, TEAL, RED],
    )
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Normal", "Fault"], range=[-0.12, 1.12])
    selected_time_marker(fig)
    return style_chart(fig, height=270)


def plot_xgb_scores():
    fig = px.line(
        x=selected["TIME"], y=pred["XGB_Score"],
        labels={"x": "Recorded simulation TIME", "y": "XGBoost model score"},
    )
    fig.update_traces(line_color=TEAL)
    fig.add_hline(y=0.5, line_dash="dash", line_color=AMBER)
    selected_time_marker(fig)
    fig.update_yaxes(range=[0, 1])
    return style_chart(fig, height=250)


def plot_ae_errors():
    fig = px.line(
        x=selected["TIME"], y=pred["AE_Error"],
        labels={"x": "Recorded simulation TIME", "y": "Autoencoder reconstruction MSE"},
    )
    fig.update_traces(line_color=AMBER)
    fig.add_hline(y=ae_threshold, line_dash="dash", line_color=RED)
    selected_time_marker(fig)
    return style_chart(fig, height=250)


def show_research_results() -> None:
    summary_path = RESULTS_DIR / "final_advanced_experiment_summary.csv"
    if not summary_path.exists():
        st.info("The final model-comparison CSV is missing from the results folder.")
        return
    summary = load_comparison(str(summary_path))
    required = {"Model", "Validation_Balanced_Accuracy", "Test_Balanced_Accuracy"}
    if not required.issubset(summary.columns):
        st.warning("The experiment summary does not contain the expected model-comparison columns.")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        return

    view = summary[["Model", "Validation_Balanced_Accuracy", "Test_Balanced_Accuracy"]].copy()
    view[["Validation_Balanced_Accuracy", "Test_Balanced_Accuracy"]] *= 100
    view = view.rename(columns={
        "Validation_Balanced_Accuracy": "Validation",
        "Test_Balanced_Accuracy": "Test",
    })
    chart = view.melt("Model", var_name="Split", value_name="Balanced accuracy (%)")
    fig = px.bar(
        chart, x="Model", y="Balanced accuracy (%)", color="Split", barmode="group",
        color_discrete_sequence=[TEAL, AMBER],
        labels={"Model": "ML model", "Split": "Dataset"},
    )
    fig.update_yaxes(range=[0, 105])
    fig.update_layout(legend_title_text="", bargap=0.35)
    st.plotly_chart(style_chart(fig, height=265), use_container_width=True)
    st.caption("Balanced accuracy averages Normal and Fault detection. Simulated held-out scenarios only.")
    with st.expander("See exact validation and test scores", expanded=False):
        st.dataframe(
            view.rename(columns={"Validation": "Validation (%)", "Test": "Test (%)"}).round(2),
            use_container_width=True, hide_index=True,
        )


def show_stress_tests() -> None:
    st.write(
        "Three fault-labelled scenarios (05, 08, 14) were excluded from revised model training "
        "because their time-aligned sensor traces matched normal data. The examples below "
        "illustrate this detectability limitation."
    )
    original_path = DATA_DIR / "npp_prepared.csv"
    if not original_path.exists():
        st.info("To display these original-scenario examples, add prepared_data/npp_prepared.csv.")
        return
    original_df = load_csv(str(original_path))
    if any(col not in original_df.columns for col in ["Scenario_ID", *features]):
        st.error("The original dataset does not contain the required scenario and sensor columns.")
        return
    names = {
        5: "Spark Presence for Hydrogen Burn",
        8: "Anticipated Transient without Scram",
        14: "Moderator Dilution",
    }
    records = []
    for scenario_id, title in names.items():
        group = original_df.loc[original_df["Scenario_ID"] == scenario_id]
        if group.empty:
            records.append({"Scenario": title, "Status": "Not found"})
            continue
        sample = group.iloc[[len(group) // 2]]
        prediction = predict_batch(sample).iloc[0]
        records.append({
            "Scenario": f"{scenario_id:02d} · {title}",
            "Dataset label": "Fault",
            "Random Forest": prediction_label(int(prediction["RF"])),
            "XGBoost": prediction_label(int(prediction["XGBoost"])),
            "Autoencoder": prediction_label(int(prediction["Autoencoder"])),
        })
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)
    st.caption("One middle record from each excluded scenario; not an exhaustive performance test.")
    st.warning("Identical sensor inputs cannot reliably support opposite labels. No sensor-only model can resolve this ambiguity without new information.")


simulator_tab, research_tab = st.tabs(["Simulator", "Research & Testing"])

with simulator_tab:
    if st.session_state.dashboard_mode == "Explore":
        st.markdown(
            '<div class="quick-help">Choose a scenario and recorded step on the left → '
            'read the AI result → compare the models → view a sensor trend.</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.dashboard_mode == "Guided Demo":
        stage = GUIDED_STAGES[st.session_state.guided_stage]
        st.markdown(f"### Guided Demo — {stage['name']}")
        st.progress((st.session_state.guided_stage + 1) / len(GUIDED_STAGES))
        st.markdown(f"**{stage['goal']}**")
        st.info(stage["talk"])
        left, right = st.columns(2)
        with left:
            st.button(
                "← Previous stage",
                disabled=st.session_state.guided_stage == 0,
                use_container_width=True,
                on_click=apply_demo_stage,
                args=(st.session_state.guided_stage - 1,),
            )
        with right:
            last = st.session_state.guided_stage == len(GUIDED_STAGES) - 1
            st.button(
                "↺ Restart demo" if last else "Next stage →",
                use_container_width=True,
                type="primary",
                on_click=apply_demo_stage,
                args=(0 if last else st.session_state.guided_stage + 1,),
            )
        st.caption("Next Stage loads the next demonstration example automatically.")

    consensus = prediction_label(1 if majority_fault else 0)
    comparison = f"{fault_votes} fault · {normal_votes} normal"
    st.markdown(
        f'<div class="status-panel {"fault" if majority_fault else "normal"}">'
        f'<div class="status-label">Overall AI result · majority of 3 models</div>'
        f'<div class="status-title">{"FAULT DETECTED" if majority_fault else "NORMAL"}</div>'
        f'<div class="status-explain">{fault_votes} of 3 models predict Fault. '
        f'Recorded label: <strong>{prediction_label(actual)}</strong> · '
        f'TIME: {selected_time:g}. Majority is a display summary, not another trained model.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Model predictions")
    c1, c2, c3 = st.columns(3)
    for box, key in zip([c1, c2, c3], model_keys):
        box.metric(model_names[key], prediction_label(model_predictions[key]))
    if not full_agreement:
        st.caption("Note: Models disagree on this record. The majority is not a safety decision.")
    if consensus != prediction_label(actual):
        st.warning("The majority prediction differs from this recorded label.")

    # Show one clearly relevant graph per guided stage, instead of stacking graphs.
    is_guided = st.session_state.dashboard_mode == "Guided Demo"
    active_stage = st.session_state.guided_stage if is_guided else -1
    show_sensor = not is_guided or active_stage in (0, 1)

    if show_sensor:
        st.markdown("#### Sensor trend")
        preferred = [s for s in ["P", "TAVG", "DNBR", "WFWA", "WSTB", "DWB", "RM1", "RM4"] if s in features]
        sensor_options = preferred + [s for s in features if s not in preferred]
        if "sensor_select" not in st.session_state or st.session_state.sensor_select not in sensor_options:
            st.session_state.sensor_select = sensor_options[0]
        sensor_choice = st.selectbox(
            "Sensor to view", sensor_options, key="sensor_select",
            help="The dotted vertical line indicates the selected recorded step.",
        )
        st.plotly_chart(plot_sensor_trend(sensor_choice), use_container_width=True)
        st.caption(
            f"{sensor_choice} reading: {float(row[sensor_choice]):,.5g} · "
            "Dotted line = selected step. Units depend on the sensor."
        )
    elif active_stage == 2:
        st.markdown("#### Where do the models disagree?")
        st.plotly_chart(plot_prediction_timeline(), use_container_width=True)
        st.caption("Normal = 0; Fault = 1. These are stored simulation records, not live observations.")
    elif active_stage == 3:
        st.markdown("#### Autoencoder anomaly score")
        st.plotly_chart(plot_ae_errors(), use_container_width=True)
        st.caption(f"A reconstruction error above {ae_threshold:.8g} triggers its Fault prediction.")
    elif active_stage == 4:
        st.markdown("#### Key findings")
        st.markdown(
            "- The selected simulated test split favored XGBoost and Autoencoder.\n"
            "- Random Forest struggled with one held-out fault scenario.\n"
            "- Some fault-labelled simulations are indistinguishable from normal data."
        )
        st.caption("Open **Research & Testing** for full metrics, sensor sensitivity and stress-test evidence.")

    with st.expander("Why did the models predict this? (advanced)", expanded=False):
        st.markdown("**XGBoost model score**")
        st.metric("XGBoost fault score", f"{float(current['XGB_Score']) * 100:.2f}%")
        st.caption("An uncalibrated model score (0.5 is its decision threshold), not a verified real-world incident probability.")
        st.plotly_chart(plot_xgb_scores(), use_container_width=True)
        st.markdown("**Autoencoder reconstruction error**")
        st.metric("Reconstruction MSE", f"{float(current['AE_Error']):.6g}")
        st.caption(f"Fixed anomaly threshold: {ae_threshold:.8g}. Error above the threshold is labelled anomalous.")
        st.plotly_chart(plot_ae_errors(), use_container_width=True)
        st.caption("The Autoencoder applies signed-log preprocessing, a training-fitted RobustScaler and clipping. It is sensitive to selected sensors.")

    with st.expander("Compare predictions over time", expanded=False):
        st.plotly_chart(plot_prediction_timeline(), use_container_width=True)
        st.caption("These are recorded-time predictions across the selected simulation scenario.")

    with st.expander(f"View all {len(features)} sensor readings", expanded=False):
        sensor_table = pd.DataFrame({
            "Sensor": features,
            "Selected record reading": [row[name] for name in features],
        })
        st.dataframe(sensor_table, use_container_width=True, hide_index=True)


with research_tab:
    st.markdown("### Research & Testing")
    st.caption("Final model evaluation on held-out simulated fault scenarios. These results are not real-plant performance estimates.")
    st.markdown("#### Model comparison")
    show_research_results()
    with st.expander("Important limitations and robustness findings", expanded=False):
        st.markdown(
            "**Generalization:** One normal-operation run was available. Nearby records are correlated, "
            "and the data are simulated, not independent real-plant measurements."
        )
        st.markdown(
            "**Sensor sensitivity:** Removing five influential sensors from Autoencoder scoring "
            "reduced validation balanced accuracy from 100% to 66.81%."
        )
        st.markdown(
            "**Undetectable examples:** Some fault-labelled scenarios have the same sensor values "
            "as normal operation and cannot be distinguished using these sensors alone."
        )
    scenario_result_path = RESULTS_DIR / "advanced_test_scenario_results.csv"
    if scenario_result_path.exists():
        with st.expander("Performance by held-out test scenario", expanded=False):
            st.dataframe(load_comparison(str(scenario_result_path)), hide_index=True, use_container_width=True)

    with st.expander("XGBoost — influential sensors", expanded=False):
        importance_path = RESULTS_DIR / "advanced_xgb_feature_importance.csv"
        if importance_path.exists():
            importance = load_comparison(str(importance_path)).head(15)
            if {"Sensor", "Importance"}.issubset(importance.columns):
                fig = px.bar(
                    importance.sort_values("Importance"),
                    x="Importance", y="Sensor", orientation="h",
                )
                fig.update_traces(marker_color=TEAL)
                st.plotly_chart(style_chart(fig, height=420), use_container_width=True)
                st.caption("Feature importance indicates the model's use of sensors, not proof of physical causation.")
            else:
                st.warning("The feature-importance CSV is missing expected columns.")
        else:
            st.info("Advanced XGBoost feature-importance CSV is unavailable.")

    with st.expander("Stress test — fault scenarios 05, 08 and 14", expanded=False):
        show_stress_tests()

st.divider()
st.caption(
    "NPP Sentinel AI · Offline PCTRAN data · Educational prototype only · "
    "Not validated for safety-critical use"
)
