
import io
import textwrap

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Restaurant Revenue Prediction",
    page_icon="🍽️",
    layout="wide"
)


# --------------------------------
# 2. Load Model and Dataset
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("restaurant_data.csv")


@st.cache_data
def load_metrics():
    with open("metrics.json", "r") as file:
        return json.load(file)


model = load_model()
data = load_data()
metrics = load_metrics()


FEATURE_COLUMNS = [
    "customers",
    "average_order_value",
    "marketing_spend",
    "employees",
    "operating_hours",
    "online_orders",
    "weekend"
]


@st.cache_data
def read_uploaded_file(file_bytes, file_name):
    """Read an uploaded CSV or Excel file into a DataFrame."""
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))

    if file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))

    raise ValueError("Unsupported file type. Upload a .csv, .xlsx, or .xls file.")


def prepare_prediction_features(df):
    """Validate an uploaded DataFrame and return model-ready features."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.astype(str).str.strip().str.lower()

    missing = [col for col in FEATURE_COLUMNS if col not in cleaned.columns]
    if missing:
        return None, (
            "Missing required column(s): " + ", ".join(missing) +
            ". Required columns: " + ", ".join(FEATURE_COLUMNS)
        )

    features = cleaned[FEATURE_COLUMNS].copy()

    if features["weekend"].dtype == object or isinstance(
        features["weekend"].dtype, pd.CategoricalDtype
    ):
        features["weekend"] = (
            features["weekend"]
            .astype(str).str.strip().str.lower()
            .map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
        )

    for col in FEATURE_COLUMNS:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    return features, None


# --------------------------------
# 3. Custom CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
    color: #1e293b;
}

.main-title {
    color: #17365D;
    font-size: 38px;
    font-weight: bold;
    line-height: 1.25;
    margin-bottom: 4px;
}

.subtitle {
    color: #64748b;
    font-size: 17px;
    margin-top: 0;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #1e293b;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# 4. Sidebar Navigation
# --------------------------------

st.sidebar.title("🍽️ Restaurant AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Revenue Prediction",
        "Upload & Predict",
        "Analytics",
        "Model Performance",
        "About Project"
    ]
)

active_data = st.session_state.get("uploaded_data")
if active_data is None:
    active_data = data


# --------------------------------
# 5. Home Page
# --------------------------------

if page == "Home":

    st.markdown(
        '<div class="main-title">Restaurant Revenue Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning Based Revenue Prediction System</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", len(active_data))

    with col2:
        feature_count = len(active_data.columns) - (
            1 if "revenue" in active_data.columns else 0
        )
        st.metric("Input Features", feature_count)

    with col3:
        st.metric(
            "R² Score",
            f'{metrics["r2_score"]:.2%}'
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        active_data.head(10),
        width="stretch"
    )

    st.subheader("Project Overview")

    st.markdown(textwrap.dedent("""
        This project predicts restaurant revenue using
        Machine Learning regression algorithms.

        Users can enter restaurant operational information
        and receive an estimated revenue prediction, either
        one at a time or in bulk by uploading a CSV or Excel file.
    """))


# --------------------------------
# 6. Revenue Prediction Page
# --------------------------------

elif page == "Revenue Prediction":

    st.title("💰 Restaurant Revenue Prediction")

    st.write(
        "Enter restaurant information to predict revenue."
    )

    with st.form("revenue_form"):

        col1, col2 = st.columns(2)

        with col1:

            customers = st.number_input(
                "Number of Customers",
                min_value=0,
                value=100
            )

            average_order_value = st.number_input(
                "Average Order Value",
                min_value=0.0,
                value=250.0
            )

            marketing_spend = st.number_input(
                "Marketing Spend",
                min_value=0.0,
                value=1000.0
            )

            employees = st.number_input(
                "Number of Employees",
                min_value=0,
                value=10
            )

        with col2:

            operating_hours = st.number_input(
                "Operating Hours",
                min_value=0.0,
                max_value=24.0,
                value=12.0
            )

            online_orders = st.number_input(
                "Online Orders",
                min_value=0,
                value=50
            )

            weekend = st.selectbox(
                "Is it Weekend?",
                ["No", "Yes"]
            )

        submitted = st.form_submit_button(
            "Predict Revenue"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "customers": customers,
            "average_order_value": average_order_value,
            "marketing_spend": marketing_spend,
            "employees": employees,
            "operating_hours": operating_hours,
            "online_orders": online_orders,
            "weekend": 1 if weekend == "Yes" else 0
        }])

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Restaurant Revenue",
            f"{prediction:,.2f}"
        )

        st.success(
            "Revenue prediction completed successfully!"
        )


# --------------------------------
# 6b. Upload & Predict Page
# --------------------------------

elif page == "Upload & Predict":

    st.title("📁 Upload CSV / Excel & Predict Revenue")

    st.write(
        "Upload a CSV or Excel file (.csv, .xlsx, .xls) containing "
        "restaurant operational data to generate predictions for all rows."
    )

    st.caption("Required columns: " + ", ".join(FEATURE_COLUMNS))

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"]
    )

    uploaded_data = None

    if uploaded_file is None:
        st.session_state.pop("uploaded_data", None)
        st.session_state.pop("uploaded_file_name", None)
    else:
        try:
            uploaded_data = read_uploaded_file(
                uploaded_file.getvalue(),
                uploaded_file.name
            )
        except ImportError:
            st.error(
                "Excel files require openpyxl (.xlsx) or xlrd (.xls). "
                "Install them with: pip install openpyxl xlrd"
            )
        except Exception as exc:
            st.error(f"Could not read the uploaded file: {exc}")

    if uploaded_data is not None:

        uploaded_data.columns = (
            uploaded_data.columns.astype(str).str.strip().str.lower()
        )
        st.session_state["uploaded_data"] = uploaded_data
        st.session_state["uploaded_file_name"] = uploaded_file.name

        st.divider()
        st.subheader("Uploaded Data Preview")

        col1, col2 = st.columns(2)
        col1.metric("Rows", len(uploaded_data))
        col2.metric("Columns", len(uploaded_data.columns))

        st.dataframe(
            uploaded_data.head(10),
            width="stretch"
        )

        features, error = prepare_prediction_features(uploaded_data)

        if error:
            st.error(error)
        elif features.empty:
            st.warning("The uploaded file contains no rows to predict.")
        else:
            st.divider()
            st.subheader("Bulk Prediction")

            with st.spinner("Generating predictions..."):
                predictions = model.predict(features)

            results = uploaded_data.copy()
            results.columns = results.columns.astype(str).str.strip().str.lower()
            results["predicted_revenue"] = predictions

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Rows", len(results))
            m2.metric("Average Predicted Revenue", f"{predictions.mean():,.2f}")
            m3.metric("Total Predicted Revenue", f"{predictions.sum():,.2f}")

            st.dataframe(
                results,
                width="stretch"
            )

            st.download_button(
                label="Download Predictions as CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="restaurant_revenue_predictions.csv",
                mime="text/csv"
            )

            st.success("Bulk prediction completed successfully!")


# --------------------------------
# 7. Analytics Page
# --------------------------------

elif page == "Analytics":

    uploaded_data = st.session_state.get("uploaded_data")

    if uploaded_data is not None:

        st.title("📊 Restaurant Revenue Analytics")
        st.caption(
            "Dataset: " +
            st.session_state.get("uploaded_file_name", "Uploaded file")
        )

        has_revenue = "revenue" in uploaded_data.columns
        has_customers = "customers" in uploaded_data.columns

        if has_revenue and has_customers:
            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Revenue Distribution")

                fig, ax = plt.subplots(figsize=(7, 4))

                sns.histplot(
                    data=uploaded_data,
                    x="revenue",
                    kde=True,
                    ax=ax
                )

                ax.set_title("Revenue Distribution")

                st.pyplot(fig)

                plt.close(fig)

            with col2:

                st.subheader("Customers vs Revenue")

                fig, ax = plt.subplots(figsize=(7, 4))

                sns.scatterplot(
                    data=uploaded_data,
                    x="customers",
                    y="revenue",
                    ax=ax
                )

                ax.set_title("Customers vs Revenue")

                st.pyplot(fig)

                plt.close(fig)

        elif has_revenue:

            st.subheader("Revenue Distribution")

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.histplot(
                data=uploaded_data,
                x="revenue",
                kde=True,
                ax=ax
            )

            ax.set_title("Revenue Distribution")

            st.pyplot(fig)

            plt.close(fig)

        else:
            st.info(
                "The uploaded dataset has no 'revenue' column, "
                "so revenue charts are unavailable."
            )

        correlation = uploaded_data.corr(numeric_only=True)

        if not correlation.empty:
            st.subheader("Feature Correlation")

            fig, ax = plt.subplots(figsize=(10, 6))

            sns.heatmap(
                correlation,
                annot=True,
                cmap="Blues",
                ax=ax
            )

            st.pyplot(fig)

            plt.close(fig)


# --------------------------------
# 8. Model Performance
# --------------------------------

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.metric(
        "Selected Model",
        metrics["best_model"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        f'{metrics["mae"]:,.2f}'
    )

    col2.metric(
        "RMSE",
        f'{metrics["rmse"]:,.2f}'
    )

    col3.metric(
        "R² Score",
        f'{metrics["r2_score"]:.2%}'
    )

    st.subheader("Model Comparison")

    comparison = pd.DataFrame(
        metrics["model_comparison"].items(),
        columns=["Model", "Cross Validation RMSE"]
    )
    

    st.bar_chart(
        comparison.set_index("Model")
    )

    st.dataframe(
        comparison,
        width="stretch"
    )


# --------------------------------
# 9. About Project
# --------------------------------

elif page == "About Project":

    st.title("About This Project")

    st.markdown(textwrap.dedent("""
        **Project Name:** Restaurant Revenue Prediction

        **Project Type:** Machine Learning Regression

        **Programming Language:** Python

        **Framework:** Streamlit

        **Dataset:** Restaurant Revenue Dataset

        ### Machine Learning Algorithms

        1. Linear Regression
        2. Ridge Regression
        3. Random Forest Regression
        4. Gradient Boosting Regression

        ### Evaluation Metrics

        1. Mean Absolute Error
        2. Root Mean Squared Error
        3. R² Score

        ### Libraries

        - Pandas
        - NumPy
        - Scikit-learn
        - Matplotlib
        - Seaborn
        - Streamlit
        - OpenPyXL
        - Xlrd
    """))


# --------------------------------
# 10. Footer
# --------------------------------

st.divider()

st.caption(
    "Restaurant Revenue Prediction | "
    "Machine Learning Project | Python & Streamlit"
)
