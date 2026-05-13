# loan_portfolio_dashboard.py — Power BI–style Loan Approval Dashboard
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- CUSTOM THEME ----------
st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(180deg, #001f2b 0%, #013a4d 40%, #015f6b 100%);
            color: white;
            font-family: 'Segoe UI', sans-serif;
        }
        h1, h2, h3, h4 {
            color: #fdd835 !important;
            font-weight: 600;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
        .metric {
            background: rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 4px 10px rgba(0,0,0,0.3);
        }
        .footer {
            text-align: center;
            font-size: 13px;
            margin-top: 50px;
            color: #ccc;
        }
    </style>
""", unsafe_allow_html=True)

st.title("💰 Loan Approval Intelligence Dashboard")

# ---------- LOAD DATA ----------
@st.cache_data
def load_data(path="loan_dataset_50.xlsx"):
    df = pd.read_excel(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

try:
    df = load_data("loan_dataset_50.xlsx")
except Exception as e:
    st.error(f"Dataset not found: {e}")
    st.stop()

# ---------- SIDEBAR ----------
st.sidebar.header("📊 Dashboard Controls")
st.sidebar.write(f"**Records:** {len(df)}")
st.sidebar.download_button("⬇️ Download Dataset (CSV)", df.to_csv(index=False).encode(), "loan_dataset.csv")

# ---------- TABS ----------
tabs = st.tabs(["Overview", "Visualizations", "Modeling & Explainability", "Predict New Applicant"])

# ---------- TAB 1: OVERVIEW ----------
with tabs[0]:
    st.header("📂 Dataset Overview")
    left, right = st.columns([2, 1])
    with left:
        st.dataframe(df.head(10))
    with right:
        st.metric("Total Applicants", f"{len(df):,}")
        if 'loan_status' in df.columns:
            approved = df['loan_status'].astype(str).str.lower().isin(['approved','y','1','true']).sum()
            st.metric("Approved", approved)
            st.metric("Approval Rate", f"{approved/len(df)*100:.1f}%")
    st.markdown("### Descriptive Summary")
    st.dataframe(df.describe(include='all').transpose())

# ---------- TAB 2: VISUALIZATIONS ----------
with tabs[1]:
    st.header("📊 Data Visualizations — Power BI Style")

    # Pie chart — Loan Status
    if 'loan_status' in df.columns:
        counts = df['loan_status'].value_counts()
        pie = px.pie(
            names=counts.index, 
            values=counts.values, 
            title="Loan Status Distribution",
            color_discrete_sequence=px.colors.sequential.Tealgrn
        )
        st.plotly_chart(pie, use_container_width=True)

    # Scatter — Income vs Loan
    if 'applicantincome' in df.columns and 'loanamount' in df.columns:
        scatter = px.scatter(
            df, x='applicantincome', y='loanamount', color='loan_status',
            title="Applicant Income vs Loan Amount",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        st.plotly_chart(scatter, use_container_width=True)

    # Heatmap
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] > 1:
        corr = num.corr()
        heat = px.imshow(
            corr, text_auto=True, color_continuous_scale='Tealrose',
            title="Feature Correlation Heatmap"
        )
        st.plotly_chart(heat, use_container_width=True)

    # Bar — Credit History
    if 'credit_history' in df.columns and 'loan_status' in df.columns:
        bar = px.histogram(df, x='credit_history', color='loan_status',
                           barmode='group', title="Credit History vs Loan Status")
        st.plotly_chart(bar, use_container_width=True)

# ---------- TAB 3: MODELING ----------
with tabs[2]:
    st.header("🤖 Machine Learning Model Comparison")

    # Encoding + splitting
    df = df.copy()
    le = LabelEncoder()
    for col in df.select_dtypes('object').columns:
        df[col] = le.fit_transform(df[col].astype(str))

    if 'loan_status' not in df.columns:
        st.warning("Missing 'Loan_Status' column.")
    else:
        X = df.drop('loan_status', axis=1)
        y = df['loan_status']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', verbosity=0)
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            auc = roc_auc_score(y_test, preds)
            results[name] = [acc, auc]

        res_df = pd.DataFrame(results, index=["Accuracy", "AUC"]).T.reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=res_df['index'], y=res_df['Accuracy'], name="Accuracy"))
        fig.add_trace(go.Bar(x=res_df['index'], y=res_df['AUC'], name="AUC"))
        fig.update_layout(barmode='group', title="Model Accuracy vs AUC", yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)

        best_model = res_df.loc[res_df['Accuracy'].idxmax(), 'index']
        st.success(f"🏆 Best Model: {best_model}")
        joblib.dump(models[best_model], "best_loan_model.pkl")

        # Export results button
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            res_df.to_excel(writer, index=False, sheet_name="ModelResults")
        st.download_button("⬇️ Download Model Comparison (Excel)", data=output.getvalue(),
                           file_name="model_results.xlsx")

        # SHAP
        try:
            explainer = shap.Explainer(models[best_model], X_train)
            shap_values = explainer(X_train)
            imp = np.abs(shap_values.values).mean(axis=0)
            imp_df = pd.DataFrame({"Feature": X_train.columns, "Importance": imp}).sort_values("Importance", ascending=False)
            shap_fig = px.bar(imp_df, x='Importance', y='Feature', orientation='h', title="Feature Importance (SHAP)")
            st.plotly_chart(shap_fig, use_container_width=True)
        except Exception as e:
            st.warning(f"SHAP importance failed: {e}")

# ---------- TAB 4: PREDICTION ----------
with tabs[3]:
    st.header("🔮 Loan Prediction — Enter Applicant Details")

    with st.form("loan_form"):
        name = st.text_input("Applicant Name")
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
        credit_history = st.selectbox("Credit History", ["Good", "Average", "Poor"])
        monthly_income = st.number_input("Monthly Income", min_value=0, value=50000)
        loan_amount = st.number_input("Loan Amount", min_value=0, value=25000)
        submit = st.form_submit_button("Predict Loan Approval")

    if submit:
        rule = loan_amount <= 0.1 * monthly_income
        st.markdown("### 📏 Rule-Based Decision")
        if rule:
            st.success("✅ Loan APPROVED (Loan ≤ 10% of Income)")
        else:
            st.error("❌ Loan DENIED (Loan > 10% of Income)")

        try:
            model = joblib.load("best_loan_model.pkl")
            input_data = np.array([[credit_score, 1 if credit_history=="Good" else 0, monthly_income, loan_amount]])
            pred = model.predict(input_data)[0]
            prob = model.predict_proba(input_data)[0][1]
            st.markdown("### 🤖 Model Prediction")
            if pred == 1:
                st.success(f"✅ Model Predicts: APPROVED (Prob: {prob:.2f})")
            else:
                st.error(f"❌ Model Predicts: DENIED (Prob: {prob:.2f})")
        except Exception as e:
            st.warning(f"Model not found: {e}")

# ---------- FOOTER ----------
st.markdown("""
<div class='footer'>
    <hr>
    Developed with ❤️ using <b>Streamlit</b> | Inspired by <b>Power BI</b> aesthetics | 
    Export-ready analytics dashboard for <b>Loan Prediction</b> projects.
</div>
""", unsafe_allow_html=True)
