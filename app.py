import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from Knn_module import load_data, prepare_data, train_knn, FEATURES
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AquaSense AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #F4F8FC !important;
        color: #18354D !important;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, h5, h6, p, label, span, li,
    .stMarkdown, [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p {
        color: #18354D;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102B46 0%, #163E60 100%) !important;
    }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 10px 12px;
        margin: 5px 0;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.17);
    }

    .brand { text-align: center; padding: 20px 5px 28px; }
    .brand-icon { font-size: 55px; }
    .brand-name { color: white !important; font-size: 26px; font-weight: 800; }
    .brand-tag { color: #B7D7EB !important; font-size: 10px; letter-spacing: 2px; margin-top: 7px; }

    .hero {
        background: linear-gradient(120deg, #103C60, #087EAA);
        padding: 38px;
        border-radius: 20px;
        margin-bottom: 30px;
        box-shadow: 0 12px 30px rgba(8,91,139,0.12);
    }
    .hero h1 { color: #FFFFFF !important; font-size: 34px; font-weight: 800; }
    .hero p { color: #E0F2FE !important; font-size: 15px; }

    .section-heading {
        color: #123B5D !important;
        font-size: 24px;
        font-weight: 800;
        margin-top: 25px;
        margin-bottom: 18px;
    }
    .page-subtitle { color: #63798E !important; font-size: 14px; margin-bottom: 25px; }

    .metric-card, .feature-card, .model-card {
        background: #FFFFFF !important;
        border: 1px solid #DFE9F2;
        border-radius: 16px;
        padding: 22px;
        min-height: 145px;
        box-shadow: 0 5px 20px rgba(25,60,90,0.04);
    }
    .metric-icon {
        background: #E7F5FB;
        width: 43px;
        height: 43px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        margin-bottom: 13px;
    }
    .metric-label { color: #70869B !important; font-size: 12px; font-weight: 600; }
    .metric-value { color: #123B5D !important; font-size: 28px; font-weight: 800; margin-top: 7px; }
    .feature-card, .model-card { padding: 25px; min-height: 160px; }
    .feature-card h3, .model-card h3 { color: #123B5D !important; }
    .feature-card p, .model-card p { color: #70869B !important; line-height: 1.7; }
    .feature-icon { font-size: 27px; }

    div[data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1px solid #DCE7F1 !important;
        border-radius: 18px !important;
        padding: 28px !important;
        box-shadow: 0 5px 20px rgba(25,60,90,0.04);
    }

    .stNumberInput input, .stTextInput input, .stDateInput input {
        background-color: #FFFFFF !important;
        color: #18354D !important;
        -webkit-text-fill-color: #18354D !important;
        border: 1px solid #CBDCE9 !important;
        border-radius: 10px !important;
        min-height: 45px;
    }
    .stNumberInput label, .stTextInput label, .stSelectbox label,
    [data-testid="stWidgetLabel"] { color: #18354D !important; font-weight: 600 !important; }

    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBDCE9 !important;
        border-radius: 10px !important;
        color: #18354D !important;
    }
    div[data-baseweb="popover"], div[data-baseweb="menu"] { background-color: #FFFFFF !important; }
    div[data-baseweb="menu"] * { color: #18354D !important; }

    .stButton button, .stFormSubmitButton button, .stDownloadButton button {
        background: linear-gradient(100deg, #087EAA, #13A1C4) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        min-height: 45px;
        font-weight: 700 !important;
    }
    .stButton button p, .stFormSubmitButton button p, .stDownloadButton button p {
        color: #FFFFFF !important;
    }
    .stButton button:hover, .stFormSubmitButton button:hover { background: #075985 !important; }

    div[data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #DFE9F2;
        padding: 19px;
        border-radius: 13px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #123B5D !important; }

    div[data-testid="stDataFrame"] { background: #FFFFFF !important; border-radius: 12px; overflow: hidden; }
    .result-box { padding: 28px; border-radius: 16px; text-align: center; font-size: 22px; font-weight: 800; margin: 20px 0; }
    .result-good { background: #E7F8EF; border: 1px solid #A6DFBD; color: #147345 !important; }
    .result-bad { background: #FFF0EF; border: 1px solid #FFC6C1; color: #B42E2E !important; }
    hr { border-color: #DFE9F2 !important; margin: 28px 0; }
    .footer { text-align: center; color: #8496A7 !important; font-size: 12px; padding: 30px 10px; border-top: 1px solid #DFE9F2; margin-top: 40px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# LOAD DATA AND TRAIN MODELS
# =====================================================

@st.cache_resource
def initialize_project():
    X, y = load_data()
    X_train, X_test, y_train, y_test = prepare_data(X, y)
    models = train_knn(X_train, y_train)

    eval_size = min(3000, len(X_test))
    X_eval = X_test.iloc[:eval_size] if isinstance(X_test, pd.DataFrame) else X_test[:eval_size]
    y_eval = y_test.iloc[:eval_size] if isinstance(y_test, (pd.Series, pd.DataFrame)) else y_test[:eval_size]

    metrics = {}
    for k, model in models.items():
        predictions = model.predict(X_eval)
        metrics[k] = {
            "Accuracy": accuracy_score(y_eval, predictions),
            "Precision": precision_score(y_eval, predictions, zero_division=0),
            "Recall": recall_score(y_eval, predictions, zero_division=0),
            "F1 Score": f1_score(y_eval, predictions, zero_division=0),
        }

    return X, y, X_test, y_test, models, metrics


try:
    with st.spinner("Loading AquaSense AI..."):
        X, y, X_test, y_test, models, metrics = initialize_project()
except Exception as error:
    st.error("Unable to load the project. Check Knn_module.py and your dataset.")
    st.exception(error)
    st.stop()

data = pd.DataFrame(X, columns=FEATURES)
data["potability"] = np.asarray(y).reshape(-1)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    """
    <div class="brand">
        <div class="brand-icon">💧</div>
        <div class="brand-name">AquaSense AI</div>
        <div class="brand-tag">WATER QUALITY INTELLIGENCE</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.markdown("### MAIN MENU")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Water Prediction", "Model Performance", "Dataset Explorer", "About Project"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="background:rgba(255,255,255,0.08);padding:18px;border-radius:12px;">
        <b>💧 Project Information</b><br><br>
        <span style="font-size:12px;">
            AI-Based Water Potability Prediction<br><br>
            Machine Learning Project<br><br>
            Python + Streamlit
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
            <h1>💧 Water Potability Prediction</h1>
            <p>Intelligent water quality analysis powered by Artificial Intelligence and Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Project Overview</div>', unsafe_allow_html=True)
    best_k = max(metrics, key=lambda key: metrics[key]["Accuracy"])

    cards = [
        ("💧", "Dataset Samples", f"{len(data):,}"),
        ("🧪", "Water Features", str(len(FEATURES))),
        ("🤖", "KNN Models", str(len(models))),
        ("📈", "Best Accuracy", f"{metrics[best_k]['Accuracy']:.1%}"),
    ]

    columns = st.columns(4)
    for column, (icon, label, value) in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-icon">{icon}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown('<div class="section-heading">Explore Our System</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🔬</div>
                <h3>Water Prediction</h3>
                <p>Enter nine water quality parameters and predict the water potability class.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <h3>Model Performance</h3>
                <p>Compare machine learning models using evaluation metrics and interactive charts.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Available AI Models")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="model-card">
                <div class="feature-icon">🤖</div>
                <h3>K-Nearest Neighbors</h3>
                <p>Two KNN models using K=3 and K=7.</p>
                <b style="color:#078BAF;">● Active</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="model-card">
                <div class="feature-icon">🧠</div>
                <h3>Neural Network</h3>
                <p>Neural Network module integration can be added after verifying its interface.</p>
                <b style="color:#C18B35;">● Integration pending</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("📊 KNN Performance Overview")

    dashboard_chart = pd.DataFrame(metrics).T
    dashboard_chart.index = [f"KNN (K={key})" for key in dashboard_chart.index]
    dashboard_chart = dashboard_chart.reset_index().rename(columns={"index": "Model"})
    dashboard_chart = dashboard_chart.melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )

    fig = px.bar(
        dashboard_chart,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".1%",
        color_discrete_sequence=["#087EAA", "#16A085", "#F4A340", "#8064A2"],
        title="KNN Model Performance",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        yaxis=dict(range=[0, 1.12], tickformat=".0%", title="Score"),
        xaxis_title="Machine Learning Model",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#18354D",
        legend_title="Evaluation Metric",
        margin=dict(t=65, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# WATER PREDICTION
# =====================================================

elif page == "Water Prediction":
    st.title("🔬 Water Quality Analysis")
    st.markdown(
        '<div class="page-subtitle">Enter your water sample measurements below.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Select Prediction Model")

    selected = st.selectbox("Choose KNN Model", ["KNN (K=3)", "KNN (K=7)"])
    k = 3 if selected == "KNN (K=3)" else 7

    st.markdown("---")
    with st.form("prediction_form"):
        st.markdown("## Water Quality Parameters")
        col1, col2, col3 = st.columns(3)

        with col1:
            ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
            hardness = st.number_input("Hardness", min_value=0.0, value=150.0)
            solids = st.number_input("Solids", min_value=0.0, value=300.0)

        with col2:
            chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0)
            sulfate = st.number_input("Sulfate", min_value=0.0, value=300.0)
            conductivity = st.number_input("Conductivity", min_value=0.0, value=400.0)

        with col3:
            organic_carbon = st.number_input("Organic Carbon", min_value=0.0, value=10.0)
            trihalomethanes = st.number_input("Trihalomethanes", min_value=0.0, value=60.0)
            turbidity = st.number_input("Turbidity", min_value=0.0, value=3.0)

        submitted = st.form_submit_button("💧 Analyze Water Sample", use_container_width=True)

    if submitted:
        sample_values = {
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity,
        }

        # Keep the prediction columns in exactly the same order as the training features.
        sample = pd.DataFrame([[sample_values[feature] for feature in FEATURES]], columns=FEATURES)

        try:
            with st.spinner("Analyzing water sample..."):
                prediction = models[k].predict(sample)[0]

            st.markdown("---")
            st.subheader("Prediction Results")
            if prediction == 1:
                st.markdown(
                    """
                    <div class="result-box result-good">
                        💧 POTABLE CLASS PREDICTED
                        <p style="font-size:13px;">
                            The selected model classified this sample as belonging to the potable class.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-box result-bad">
                        ⚠️ NOT POTABLE CLASS PREDICTED
                        <p style="font-size:13px;">
                            The selected model classified this sample as belonging to the non-potable class.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("Selected model:", selected)
            st.subheader("Sample Details")
            st.dataframe(sample, use_container_width=True, hide_index=True)
            st.caption(
                "This is a machine-learning estimate, not laboratory confirmation. "
                "Do not use this prediction alone to decide whether water is safe to drink."
            )
        except Exception as error:
            st.error("Prediction failed. Please check the model input format and feature names.")
            st.exception(error)

# =====================================================
# MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":
    st.title("📊 Model Performance")
    st.markdown(
        '<div class="page-subtitle">Evaluate and compare the performance of your KNN models.</div>',
        unsafe_allow_html=True,
    )

    best_k = max(metrics, key=lambda key: metrics[key]["Accuracy"])
    best = metrics[best_k]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{best['Accuracy']:.2%}")
    col2.metric("Precision", f"{best['Precision']:.2%}")
    col3.metric("Recall", f"{best['Recall']:.2%}")
    col4.metric("F1 Score", f"{best['F1 Score']:.2%}")

    st.markdown("---")
    st.subheader("KNN Model Comparison")

    comparison = pd.DataFrame(metrics).T
    comparison.index = [f"KNN (K={key})" for key in comparison.index]
    st.dataframe(comparison.style.format("{:.2%}"), use_container_width=True)

    st.subheader("📈 Performance Comparison")
    performance_chart = comparison.reset_index().rename(columns={"index": "Model"})
    performance_chart = performance_chart.melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )

    fig = px.bar(
        performance_chart,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".1%",
        color_discrete_sequence=["#087EAA", "#16A085"],
        title="Accuracy, Precision, Recall and F1 Score",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        yaxis=dict(range=[0, 1.12], tickformat=".0%", title="Score"),
        xaxis_title="Evaluation Metric",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#18354D",
        margin=dict(t=65, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Confusion Matrix")
    chosen_k = st.selectbox(
        "Select Model",
        sorted(models.keys()),
        format_func=lambda key: f"KNN (K={key})",
    )

    eval_size = min(3000, len(X_test))
    X_eval = X_test.iloc[:eval_size] if isinstance(X_test, pd.DataFrame) else X_test[:eval_size]
    y_eval = y_test.iloc[:eval_size] if isinstance(y_test, (pd.Series, pd.DataFrame)) else y_test[:eval_size]
    predictions = models[chosen_k].predict(X_eval)
    cm = confusion_matrix(y_eval, predictions, labels=[0, 1])

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Not Potable", "Potable"],
        y=["Not Potable", "Potable"],
        color_continuous_scale="Blues",
        labels={"x": "Predicted Class", "y": "Actual Class", "color": "Samples"},
        title=f"Confusion Matrix - KNN (K={chosen_k})",
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#18354D",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.success(f"Best model by accuracy: KNN (K={best_k})")

# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":
    st.title("📁 Dataset Explorer")
    st.markdown(
        '<div class="page-subtitle">Explore and analyze the water quality dataset.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(data):,}")
    col2.metric("Water Features", len(FEATURES))
    col3.metric("Missing Values", int(data.isnull().sum().sum()))

    st.markdown("---")
    st.subheader("Search Dataset")
    search = st.text_input("Search column", placeholder="Example: pH, hardness, turbidity")

    if search:
        matching_columns = [column for column in data.columns if search.lower() in column.lower()]
        if matching_columns:
            st.dataframe(data[matching_columns].head(200), use_container_width=True)
        else:
            st.warning("No matching columns found.")
    else:
        st.dataframe(data.head(200), use_container_width=True)

    st.caption("Showing up to 200 records.")
    st.markdown("---")
    st.subheader("Potability Distribution")

    distribution = data["potability"].value_counts().reindex([0, 1], fill_value=0)
    distribution_df = pd.DataFrame(
        {
            "Water Class": ["Not Potable", "Potable"],
            "Samples": [int(distribution.loc[0]), int(distribution.loc[1])],
        }
    )

    fig = px.pie(
        distribution_df,
        names="Water Class",
        values="Samples",
        hole=0.58,
        color="Water Class",
        color_discrete_map={"Not Potable": "#087EAA", "Potable": "#16A085"},
        title="Water Potability Distribution",
    )
    fig.update_traces(
        textinfo="label+percent",
        textposition="inside",
        hole=0.58,
        marker=dict(line=dict(color="white", width=3)),
    )
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_color="#18354D",
        legend_title="Water Class",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Statistical Summary")
    st.dataframe(data.describe().T, use_container_width=True)

    st.download_button(
        "⬇ Download Dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="water_quality_dataset.csv",
        mime="text/csv",
    )

# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":
    st.title("ℹ️ About AquaSense AI")
    st.markdown(
        """
        <div class="hero">
            <h1>💧 AquaSense AI</h1>
            <p>Smart water quality analysis using Artificial Intelligence and Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Project Objective")
    st.write(
        """
        The objective of this project is to classify water samples using their
        physicochemical characteristics. Machine learning algorithms analyze
        water quality parameters and predict the potability class.
        """
    )

    st.markdown("---")
    st.subheader("Water Quality Parameters")
    descriptions = [
        "Acidity or alkalinity of water",
        "Mineral hardness",
        "Total dissolved solids",
        "Chloramine concentration",
        "Sulfate concentration",
        "Electrical conductivity",
        "Organic carbon content",
        "Trihalomethanes concentration",
        "Water turbidity",
    ]
    parameters = pd.DataFrame({"Parameter": FEATURES, "Description": descriptions})
    st.dataframe(parameters, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Technologies Used")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🐍 Python")
        st.write("Programming language")
    with col2:
        st.markdown("### 🤖 Scikit-learn")
        st.write("Machine learning")
    with col3:
        st.markdown("### 🌐 Streamlit")
        st.write("Web application")

    st.markdown("---")
    st.subheader("AI Models")
    st.write(
        """
        **K-Nearest Neighbors (KNN)**

        Two KNN models using K=3 and K=7.

        **Neural Network**

        A separate module that can be integrated after verifying its model interface.
        """
    )

    st.markdown("---")
    st.subheader("Project Information")
    st.write("Project: Water Potability Prediction")
    st.write("Category: Artificial Intelligence")
    st.write("Frontend: Streamlit")
    st.write("Language: Python")

# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        <b style="color:#123B5D;">💧 AquaSense AI</b><br><br>
        Water Potability Prediction System<br>
        Artificial Intelligence Project | 2026<br><br>
        Designed with Python, Streamlit and Plotly
    </div>
    """,
    unsafe_allow_html=True,
)
