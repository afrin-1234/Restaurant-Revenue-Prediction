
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


# --------------------------------
# 3. Custom CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    color: #17365D;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    color: #64748b;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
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
        "Analytics",
        "Model Performance",
        "About Project"
    ]
)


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
        st.metric("Total Records", len(data))

    with col2:
        st.metric("Input Features", len(data.columns) - 1)

    with col3:
        st.metric(
            "R² Score",
            f'{metrics["r2_score"]:.2%}'
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(10),
        width="stretch"
    )

    st.subheader("Project Overview")

    st.write("""
    This project predicts restaurant revenue using
    Machine Learning regression algorithms.

    Users can enter restaurant operational information
    and receive an estimated revenue prediction.
    """)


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
# 7. Analytics Page
# --------------------------------

elif page == "Analytics":

    st.title("📊 Restaurant Revenue Analytics")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Revenue Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=data,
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
            data=data,
            x="customers",
            y="revenue",
            ax=ax
        )

        ax.set_title("Customers vs Revenue")

        st.pyplot(fig)

        plt.close(fig)

    st.subheader("Feature Correlation")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        data.corr(numeric_only=True),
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

    st.write("""
    Project Name: Restaurant Revenue Prediction

    Project Type: Machine Learning Regression

    Programming Language: Python

    Framework: Streamlit

    Dataset: Restaurant Revenue Dataset

    Machine Learning Algorithms:

    1. Linear Regression
    2. Ridge Regression
    3. Random Forest Regression
    4. Gradient Boosting Regression

    Evaluation Metrics:

    1. Mean Absolute Error
    2. Root Mean Squared Error
    3. R² Score

    Libraries:

    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    """)


# --------------------------------
# 10. Footer
# --------------------------------

st.divider()

st.caption(
    "Restaurant Revenue Prediction | "
    "Machine Learning Project | Python & Streamlit"
)
