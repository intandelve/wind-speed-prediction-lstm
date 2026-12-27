import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from predict import predict_next_wind_speed
from evaluation import get_test_predictions


# ==================================================
# Page Configuration
# ==================================================

st.set_page_config(
    page_title="Wind Speed Forecasting",
    page_icon="🌬️",
    layout="wide"
)

st.markdown("""
<style>

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #f5f9ff;
}

/* Sidebar padding */
[data-testid="stSidebar"] > div:first-child {
    padding: 2rem 1rem;
}

/* Navigation buttons */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    border: none;
    border-radius: 10px;
    padding: 12px 15px;
    text-align: left;
    font-size: 14px;
    font-weight: 500;
    background-color: transparent;
    color: #526782;
    transition: all 0.2s ease;
}

/* Hover effect */
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #e3efff;
    color: #2563a6;
    border: none;
}

/* Active button */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #dceaff;
    color: #1d4f91;
    font-weight: 600;
    border: none;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# Sidebar Navigation
# ==================================================

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <div style="font-size: 32px;">🌬️</div>
        <h2 style="margin: 5px 0 0 0; color: #1e3a5f;">
            WindFlow
        </h2>
        <p style="color: #7b8da6; font-size: 13px; margin-top: 3px;">
            Wind Speed Forecasting
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='color:#7b8da6; font-size:12px; font-weight:600;'>MENU</p>",
    unsafe_allow_html=True
)

if "page" not in st.session_state:
    st.session_state.page = "Overview"

menu_items = {
    "🏠  Overview": "Overview",
    "📈  Historical Data": "Historical Data",
    "🧠  Model Analysis": "Model Analysis",
    "🌬️  Prediction": "Prediction"
}

for label, value in menu_items.items():
    if st.sidebar.button(
        label,
        key=f"nav_{value}",
        use_container_width=True,
        type="primary" if st.session_state.page == value else "secondary"
    ):
        st.session_state.page = value

page = st.session_state.page

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style="
        background-color: #edf5ff;
        padding: 14px;
        border-radius: 12px;
        margin-top: 15px;
    ">
        <p style="color:#1e3a5f; font-weight:600; margin:0;">
            📍 Nanjing, China
        </p>
        <p style="color:#6b7f99; font-size:12px; margin:5px 0 0 0;">
            ERA5 Reanalysis Data<br>
            LSTM Forecasting Model
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='color:#9aa9bb; font-size:11px; text-align:center; margin-top:25px;'>WindFlow · AI Forecasting</p>",
    unsafe_allow_html=True
)
# ==================================================
# Header
# ==================================================
# ==================================================
# Page Header
# ==================================================

if page == "Overview":
    st.markdown("""
        <h1 style="color:#1e3a5f; margin-bottom:5px;">
            🌬️ Wind Speed Forecasting
        </h1>
        <p style="color:#7b8da6; font-size:15px;">
            An LSTM-based forecasting system using ERA5 data.
        </p>
    """, unsafe_allow_html=True)

elif page == "Historical Data":
    st.markdown("""
        <h1 style="color:#1e3a5f; margin-bottom:5px;">
            📈 Historical Wind Speed
        </h1>
        <p style="color:#7b8da6; font-size:15px;">
            Historical ERA5 observations in Nanjing, China.
        </p>
    """, unsafe_allow_html=True)

elif page == "Model Analysis":
    st.markdown("""
        <h1 style="color:#1e3a5f; margin-bottom:5px;">
            🧠 Model Analysis
        </h1>
        <p style="color:#7b8da6; font-size:15px;">
            LSTM evaluation and training performance.
        </p>
    """, unsafe_allow_html=True)

elif page == "Prediction":
    st.markdown("""
        <h1 style="color:#1e3a5f; margin-bottom:5px;">
            🌬️ Wind Speed Prediction
        </h1>
        <p style="color:#7b8da6; font-size:15px;">
            Generate a forecast for the next 6-hour interval.
        </p>
    """, unsafe_allow_html=True)

st.divider()
# ==================================================
# Project Overview
# ==================================================

if page == "Overview":

    st.subheader("Project Overview")
    st.caption("A summary of the forecasting system and dataset.")


    st.markdown("**Dataset Information**")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Location", "Nanjing, China")

    with col2:
        st.metric("Forecast Horizon", "6 Hours")

    with col3:
        st.metric("Model Architecture", "LSTM")

    st.markdown("#### Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "ERA5")

    with col2:
        st.metric("Data Period", "2021–2026")

    with col3:
        st.metric("Observations", "8,649")

    st.divider()


# ==================================================
# Model Performance
# ==================================================

if page in ["Overview", "Model Analysis"]:

    st.subheader("Model Performance")
    st.caption("Evaluation results on the held-out test dataset.")

    metrics = pd.read_csv(
        "data/processed/model_metrics.csv"
    ).iloc[0]

    col1, col2, col3 = st.columns(3)

    metric_style = """
        <div style="
            background-color: #f3f7fc;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #e2ebf5;
        ">
            <p style="color:#71839b; font-size:14px; margin:0;">
                {label}
            </p>
            <h2 style="color:#1e3a5f; margin:8px 0 0 0;">
                {value}
            </h2>
            <p style="color:#91a0b3; font-size:12px; margin:4px 0 0 0;">
                {description}
            </p>
        </div>
    """

    with col1:
        st.markdown(
            metric_style.format(
                label="MAE",
                value=f"{metrics['MAE']:.4f} m/s",
                description="Mean Absolute Error"
            ),
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            metric_style.format(
                label="RMSE",
                value=f"{metrics['RMSE']:.4f} m/s",
                description="Root Mean Squared Error"
            ),
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            metric_style.format(
                label="R² Score",
                value=f"{metrics['R2']:.4f}",
                description="Coefficient of Determination"
            ),
            unsafe_allow_html=True
        )

    st.divider()


# ==================================================
# Historical Wind Speed
# ==================================================

if page in ["Overview", "Historical Data"]:

    st.subheader("Historical Wind Speed")
    st.caption("Six-hourly wind speed observations from ERA5.")

    df = pd.read_csv(
        "data/processed/nanjing_wind_6hourly.csv"
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    fig = px.line(
        df,
        x="timestamp",
        y="wind_speed",
        labels={
            "timestamp": "Date",
            "wind_speed": "Wind Speed (m/s)"
        },
        template="plotly_white"
    )

    fig.update_traces(
        line=dict(width=1.5),
        hovertemplate=(
            "<b>%{x|%d %b %Y, %H:%M}</b><br>"
            "Wind Speed: %{y:.2f} m/s"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        height=420,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=25, b=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(
            family="Arial",
            color="#526782"
        ),
        xaxis=dict(
            title="Date",
            showgrid=False,
            linecolor="#dce5ef"
        ),
        yaxis=dict(
            title="Wind Speed (m/s)",
            showgrid=True,
            gridcolor="#edf1f5",
            zeroline=False
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()



# ==================================================
# Actual vs. Predicted
# ==================================================

if page in ["Overview", "Model Analysis"]:

    st.subheader("Actual vs. Predicted Wind Speed")
    st.caption("Comparison between actual observations and LSTM predictions on the test dataset.")

    actual, predictions = get_test_predictions()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=actual,
            mode="lines",
            name="Actual",
            line=dict(width=1.8, color="#2563a6")
        )
    )

    fig.add_trace(
        go.Scatter(
            y=predictions,
            mode="lines",
            name="Predicted",
            line=dict(width=1.8, color="#f0a44b")
        )
    )

    fig.update_layout(
        height=420,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(
            family="Arial",
            color="#526782"
        ),
        xaxis=dict(
            title="Time Step (6-hour intervals)",
            showgrid=False,
            linecolor="#dce5ef"
        ),
        yaxis=dict(
            title="Wind Speed (m/s)",
            showgrid=True,
            gridcolor="#edf1f5",
            zeroline=False
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

# ==================================================
# Model Training Progress
# ==================================================

if page in ["Overview", "Model Analysis"]:

    st.subheader("Model Training Progress")
    st.caption("Training and validation loss over epochs.")

    history = pd.read_csv(
        "data/processed/training_history.csv"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["epoch"],
            y=history["training_loss"],
            mode="lines",
            name="Training Loss",
            line=dict(width=2, color="#2563a6")
        )
    )

    fig.add_trace(
        go.Scatter(
            x=history["epoch"],
            y=history["validation_loss"],
            mode="lines",
            name="Validation Loss",
            line=dict(width=2, color="#f0a44b")
        )
    )

    fig.update_layout(
        height=420,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(
            family="Arial",
            color="#526782"
        ),
        xaxis=dict(
            title="Epoch",
            showgrid=False,
            linecolor="#dce5ef"
        ),
        yaxis=dict(
            title="MSE Loss",
            showgrid=True,
            gridcolor="#edf1f5",
            zeroline=False
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

# ==================================================
# Next 6-Hour Prediction
# ==================================================

if page in ["Overview", "Prediction"]:

    st.subheader("Next 6-Hour Wind Speed Prediction")
    st.caption("Generate a forecast using the trained LSTM model.")

    st.markdown("""
        <div style="
            background-color: #f3f7fc;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #e2ebf5;
            margin-bottom: 15px;
        ">
            <p style="color:#526782; margin:0; font-size:14px;">
                Forecast Location
            </p>
            <h3 style="color:#1e3a5f; margin:5px 0;">
                📍 Nanjing, China
            </h3>
            <p style="color:#71839b; margin:0; font-size:13px;">
                Forecast Horizon: 6 Hours
            </p>
        </div>
    """, unsafe_allow_html=True)

    if st.button(
        "🌬️ Generate Prediction",
        key="predict_wind_button",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Generating prediction..."):

            prediction, forecast_time = predict_next_wind_speed()

        st.success("Prediction completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Predicted Wind Speed",
                value=f"{prediction:.3f} m/s"
            )

        with col2:
            st.metric(
                label="Forecast Time",
                value=forecast_time.strftime("%Y-%m-%d %H:%M")
            )

        st.caption(
            "Forecast is based on the next 6-hour step "
            "after the latest available ERA5 observation."
        )

    st.divider()

# ==================================================
# Footer
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Wind Speed Forecasting"
)

st.sidebar.caption(
    "LSTM | ERA5 Reanalysis Data"
)

st.caption(
    "Developed for academic and research purposes."
)

st.caption(
    "Note: Forecasts are generated from the latest available ERA5 observation "
    "and do not represent real-time weather conditions."
)