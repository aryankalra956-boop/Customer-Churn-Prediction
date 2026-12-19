
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# LOAD DATA AND MODEL
@st.cache_resource
def load_model():
    return joblib.load("MODELS/churn_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("DATA/Telco_customer_churn.csv")

model = load_model()
df = load_data()

# HEADER
st.title("📊 Customer Churn Prediction")
st.subheader("AI-Powered Customer Retention Analytics")
st.write(
    "Analyze customer behaviour and predict "
    "the possibility of customer churn using Machine Learning."
)

st.divider()

# DASHBOARD METRICS
total_customers = len(df)
churned = int(df["Churn Value"].sum())
retained = total_customers - churned
churn_rate = (churned / total_customers) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Customers Retained", f"{retained:,}")
col3.metric("Customers Churned", f"{churned:,}")
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# DATA VISUALIZATION
st.header("Customer Analytics")

chart1, chart2 = st.columns(2)

with chart1:
    churn_data = pd.DataFrame({
        "Customer Status": ["Retained", "Churned"],
        "Customers": [retained, churned]
    })

    fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        title="Customer Churn Distribution",
        hole=0.45
    )
    st.plotly_chart(fig, use_container_width=True)

with chart2:
    contract_data = (
        df.groupby("Contract")["Churn Value"]
        .mean()
        .reset_index()
    )

    contract_data["Churn Percentage"] = (
        contract_data["Churn Value"] * 100
    )

    fig2 = px.bar(
        contract_data,
        x="Contract",
        y="Churn Percentage",
        title="Churn Rate by Contract Type",
        labels={"Churn Percentage": "Churn Rate (%)"}
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# CUSTOMER PREDICTION
st.header("Individual Customer Prediction")

st.write(
    "Enter customer information below to estimate "
    "whether the customer is likely to leave the service."
)

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)", 0, 72, 12
        )

        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

    with col2:
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

    if submitted:

        customer = pd.DataFrame([{
            "Gender": gender,
            "Senior Citizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure Months": tenure,
            "Phone Service": phone,
            "Multiple Lines": multiple,
            "Internet Service": internet,
            "Online Security": security,
            "Online Backup": backup,
            "Device Protection": protection,
            "Tech Support": support,
            "Streaming TV": tv,
            "Streaming Movies": movies,
            "Contract": contract,
            "Paperless Billing": paperless,
            "Payment Method": payment,
            "Monthly Charges": monthly,
            "Total Charges": total
        }])

        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.error(
                "⚠️ Customer is predicted to CHURN."
            )
            st.write(
                "Consider reviewing this customer's "
                "contract and service experience."
            )
        else:
            st.success(
                "✅ Customer is predicted to STAY."
            )
            st.write(
                "The model predicts a lower likelihood "
                "of customer churn."
            )

        st.progress(float(probability))

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project | "
    "Built using Python, Pandas, Scikit-learn and Streamlit."
)
