
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="APS Failure Detection",
    page_icon="🚛",
    layout="wide"
)

# ================= LOAD MODEL =================

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "aps_failure_model.joblib"
    return joblib.load(model_path)

model_package = load_model()

final_model = model_package["model"]
final_threshold = model_package["threshold"]
feature_names = model_package["feature_names"]

# ================= SIDEBAR =================

st.sidebar.title("🚛 APS System")

st.sidebar.caption("Machine Learning Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "🔍 Prediction",
        "📊 Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Threshold:", final_threshold)
st.sidebar.write("Features:", len(feature_names))

st.sidebar.success("Model Ready")

# ================= OVERVIEW PAGE =================

if page == "🏠 Overview":

    st.title("🚛 APS Failure Detection System")

    st.subheader("Intelligent Truck Maintenance Support")

    st.write("""
    This system uses machine learning to identify failures
    related to the Air Pressure System (APS) in Scania trucks.

    It helps maintenance teams prioritize inspections
    and reduce the cost of missed APS failures.
    """)

    st.divider()

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Records", "60,000")
    c2.metric("Testing Records", "16,000")
    c3.metric("Features", "170")

    st.divider()

    st.subheader("Final Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "97.13%")
    c2.metric("Recall", "97.33%")
    c3.metric("Precision", "44.79%")
    c4.metric("F1-Score", "61.34%")

    st.subheader("Final Test Prediction Distribution")

    overview_data = pd.DataFrame({
        "Prediction": [
            "APS Failure",
            "Non-APS Failure"
        ],
        "Count": [815, 15185]
    })

    fig = px.pie(
        overview_data,
        names="Prediction",
        values="Count",
        hole=0.5,
        color="Prediction",
        color_discrete_map={
            "APS Failure": "#EF4444",
            "Non-APS Failure": "#10B981"
        }
    )

    st.plotly_chart(fig)

    st.info(
        "The system supports maintenance decisions "
        "and does not replace professional inspection."
    )

# ================= PREDICTION PAGE =================

elif page == "🔍 Prediction":

    st.title("🔍 APS Failure Prediction")

    st.write("Upload truck sensor data in CSV format.")

    # Download empty CSV template
    template = pd.DataFrame(columns=feature_names)

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False),
        "APS_Input_Template.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Truck Data",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            # Read CSV file
            try:
                data = pd.read_csv(
                    uploaded_file,
                    na_values="na"
                )

            except pd.errors.ParserError:

                uploaded_file.seek(0)

                data = pd.read_csv(
                    uploaded_file,
                    skiprows=20,
                    na_values="na"
                )

            # Support original UCI dataset
            if not set(feature_names).issubset(data.columns):

                uploaded_file.seek(0)

                data = pd.read_csv(
                    uploaded_file,
                    skiprows=20,
                    na_values="na"
                )

            # Validate required columns
            missing_columns = [
                col for col in feature_names
                if col not in data.columns
            ]

            if missing_columns:

                st.error("Required features are missing.")
                st.write(missing_columns)
                st.stop()

            # Prepare input features
            X = data[feature_names].apply(
                pd.to_numeric,
                errors="raise"
            )

            if X.empty:
                st.error("The file contains no records.")
                st.stop()

            if np.isinf(X.to_numpy(dtype=float)).any():
                st.error("Infinite values are not allowed.")
                st.stop()

            if X.isna().all(axis=1).any():
                st.error("Some records have no sensor readings.")
                st.stop()

            st.success("File uploaded successfully!")

            st.subheader("Data Preview")

            st.dataframe(X.head())

            st.write("Number of Records:", len(X))

            # Generate predictions
            if st.button(
                "Predict APS Failure",
                type="primary"
            ):

                with st.spinner("Analyzing truck data..."):

                    scores = final_model.predict_proba(X)[:, 1]

                    predictions = (
                        scores >= final_threshold
                    ).astype(int)

                    results = pd.DataFrame({

                        "Record": np.arange(1, len(X) + 1),

                        "Prediction": np.where(
                            predictions == 1,
                            "APS Failure",
                            "Non-APS Failure"
                        ),

                        "Model Score": scores.round(4),

                        "Recommendation": np.where(
                            predictions == 1,
                            "Inspect APS System",
                            "Investigate Other Failure Causes"
                        )
                    })

                    st.session_state["results"] = results

                    st.session_state["file_id"] = (
                        uploaded_file.file_id
                    )

            # Keep results when filters are changed
            if (
                "results" in st.session_state
                and st.session_state.get("file_id")
                == uploaded_file.file_id
            ):

                results = st.session_state["results"]

                aps_count = int(
                    (results["Prediction"] == "APS Failure").sum()
                )

                non_aps_count = len(results) - aps_count

                st.divider()

                st.subheader("Prediction Results")

                c1, c2, c3 = st.columns(3)

                c1.metric("Total Records", len(results))
                c2.metric("APS Failure", aps_count)
                c3.metric("Non-APS Failure", non_aps_count)

                # Prepare chart data
                chart_data = pd.DataFrame({

                    "Prediction": [
                        "APS Failure",
                        "Non-APS Failure"
                    ],

                    "Count": [
                        aps_count,
                        non_aps_count
                    ]
                })

                chart1, chart2 = st.columns(2)

                # Pie chart
                fig1 = px.pie(
                    chart_data,
                    names="Prediction",
                    values="Count",
                    hole=0.45,
                    color="Prediction",
                    color_discrete_map={
                        "APS Failure": "#EF4444",
                        "Non-APS Failure": "#10B981"
                    },
                    title="Prediction Distribution"
                )

                chart1.plotly_chart(fig1)

                # Bar chart
                fig2 = px.bar(
                    chart_data,
                    x="Prediction",
                    y="Count",
                    color="Prediction",
                    color_discrete_map={
                        "APS Failure": "#EF4444",
                        "Non-APS Failure": "#10B981"
                    },
                    title="Failure Counts"
                )

                chart2.plotly_chart(fig2)

                # Filter results
                st.subheader("Detailed Results")

                selected_filter = st.selectbox(
                    "Filter Predictions",
                    [
                        "All Records",
                        "APS Failure",
                        "Non-APS Failure"
                    ]
                )

                if selected_filter == "All Records":

                    filtered_results = results

                else:

                    filtered_results = results[
                        results["Prediction"] == selected_filter
                    ]

                st.dataframe(filtered_results)

                st.download_button(
                    label="Download All Results",
                    data=results.to_csv(index=False),
                    file_name="APS_Predictions.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Model scores are not calibrated probabilities."
                )

                st.warning(
                    "Non-APS Failure does not mean the truck "
                    "is healthy. Professional inspection is required."
                )

        except Exception as e:

            st.error(f"Error: {e}")

# ================= PERFORMANCE PAGE =================

elif page == "📊 Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Evaluation results from the original held-out test dataset."
    )

    st.subheader("Classification Metrics")

    metrics = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ],

        "Value": [
            0.97125,
            0.44785276,
            0.97333333,
            0.6134454,
            0.99
        ]
    })

    fig = px.bar(
        metrics,
        x="Metric",
        y="Value",
        color="Metric",
        text_auto=".3f",
        range_y=[0, 1.1]
    )

    st.plotly_chart(fig)

    st.caption("ROC-AUC is rounded to approximately 0.99.")

    # Confusion matrix
    st.subheader("Confusion Matrix")

    matrix = [
        [15175, 450],
        [10, 365]
    ]

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Non-APS", "APS"],
        y=["Non-APS", "APS"],
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Count"
        },
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True Negative", "15,175")
    c2.metric("False Positive", "450")
    c3.metric("False Negative", "10")
    c4.metric("True Positive", "365")

    # Cost analysis
    st.divider()

    st.subheader("Cost Analysis")

    st.latex(r"Total\ Cost = 10 \times FP + 500 \times FN")

    c1, c2, c3 = st.columns(3)

    c1.metric("Baseline Cost", "187,500")
    c2.metric("Final Model Cost", "9,500")
    c3.metric("Cost Reduction", "94.93%")

    cost_data = pd.DataFrame({

        "Model": [
            "Baseline",
            "Random Forest"
        ],

        "Cost": [
            187500,
            9500
        ]
    })

    fig = px.bar(
        cost_data,
        x="Model",
        y="Cost",
        color="Model",
        text_auto=True
    )

    st.plotly_chart(fig)

    st.success(
        "The selected threshold prioritizes detecting "
        "APS failures while reducing total error cost."
    )

    st.warning(
        "Robustness experiments showed sensitivity to sensor noise. "
        "The system should be used with reliable sensor readings "
        "and professional inspection."
    )
