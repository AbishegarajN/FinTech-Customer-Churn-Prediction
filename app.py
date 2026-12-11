
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="FinTech Customer Churn Prediction",
    page_icon="💰",
    layout="wide"
)

# Dashboard title
st.title("💰 FinTech Customer Churn Prediction Dashboard")

st.markdown("""
### Customer Savings Account Dormancy & Churn Analysis

This dashboard helps analyze customer churn patterns
and identify customers who may be at risk of leaving.
""")

st.divider()

st.subheader("Welcome to the Customer Churn Dashboard")

st.write("""
Use this application to:
- Explore customer churn patterns.
- View customer information.
- Predict customer churn risk using Machine Learning.
- Support customer retention decisions.
""")


import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load saved model files
@st.cache_resource
def load_model_files():
    model = joblib.load(BASE_DIR / "models" / "final_churn_model.pkl")
    preprocessor = joblib.load(BASE_DIR / "models" / "final_preprocessor.pkl")
    threshold = joblib.load(BASE_DIR / "models" / "final_threshold.pkl")

    return model, preprocessor, threshold

try:
    final_model, final_preprocessor, final_threshold = load_model_files()

    st.write("Model: Logistic Regression")
    st.write(f"Prediction Threshold: {final_threshold:.4f}")

except Exception as e:
    st.error(f"Error loading model: {e}")


import pandas as pd

st.divider()
st.header("🔍 Customer Churn Prediction")

if "final_model" in globals():

    with st.form("churn_prediction_form"):

        st.subheader("Enter Customer Details")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 18, 75, 30)
            income = st.number_input("Annual Income (INR)", 12000, 3000000, 500000)
            tenure = st.number_input("Account Tenure (Months)", 1, 72, 24)
            region = st.selectbox(
                "Region", ["METRO", "TIER1", "TIER2", "RURAL"]
            )
            employment = st.selectbox(
                "Employment Type",
                ["SALARIED", "SELF-EMPLOYED", "GIG/CONTRACT",
                 "STUDENT", "UNEMPLOYED"]
            )
            plan = st.selectbox(
                "App Plan", ["BASIC", "PLUS", "PREMIUM"]
            )
            transactions = st.number_input(
                "Monthly Transactions", 0, 29, 8
            )
            spend = st.number_input(
                "Monthly Spend (INR)", 0.0, 30000.0, 1000.0
            )

        with col2:
            balance = st.number_input(
                "Average Balance (INR)", 0.0, 1000000.0, 10000.0
            )
            failed_payments = st.number_input(
                "Failed Payments (Last 6 Months)", 0, 7, 0
            )
            support_tickets = st.number_input(
                "Support Tickets (Last 6 Months)", 0, 9, 0
            )
            days_login = st.number_input(
                "Days Since Last Login", 0, 999, 5
            )
            savings_goal = st.selectbox(
                "Has Savings Goal?", [1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )
            auto_save = st.selectbox(
                "Auto Save Enabled?", [1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        submitted = st.form_submit_button("Predict Churn")

    if submitted:

        # Create engineered features
        if transactions <= 3:
            activity = "LOW"
        elif transactions <= 8:
            activity = "MEDIUM"
        else:
            activity = "HIGH"

        customer_data = pd.DataFrame([{
            "age": age,
            "annual_income_inr": income,
            "account_tenure_months": tenure,
            "monthly_transactions": transactions,
            "monthly_spend_inr": spend,
            "average_balance_inr": balance,
            "failed_payments_6m": failed_payments,
            "support_tickets_6m": support_tickets,
            "days_since_last_login": days_login,
            "has_savings_goal": savings_goal,
            "auto_save_enabled": auto_save,
            "login_999_flag": 0,
            "low_balance_flag": int(balance < 5000),
            "high_failure_flag": int(failed_payments >= 2),
            "inactive_flag": int(days_login > 15),
            "region": region,
            "employment_type": employment,
            "app_plan": plan,
            "customer_activity": activity
        }])

        transformed_data = final_preprocessor.transform(customer_data)

        probability = final_model.predict_proba(transformed_data)[0][1]

        prediction = int(probability >= final_threshold)

        st.subheader("Prediction Result")

        st.metric("Churn Probability", f"{probability * 100:.2f}%")

        if prediction == 1:
            st.error("High Churn Prediction: Customer is predicted to churn.")
        else:
            st.success("Low Churn Prediction: Customer is predicted not to churn.")


from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Create PostgreSQL connection
@st.cache_resource
def get_database_engine():

    db_config = st.secrets["postgres"]

    connection_url = URL.create(
        drivername="postgresql+psycopg2",
        username=db_config["username"],
        password=db_config["password"],
        host=db_config["host"],
        port=db_config["port"],
        database=db_config["database"]
    )

    return create_engine(connection_url)

# Test database connection
try:
    engine = get_database_engine()

    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT COUNT(*) FROM customers")
        )

        total_customers = result.scalar()



except Exception as e:

    st.error(f"Database connection failed: {e}")


# ==========================================
# 1. CUSTOMER CHURN RISK PREDICTION
# ==========================================

st.divider()
st.header("🚨 Customer Churn Risk Prediction")

if st.button("Generate Churn Risk Predictions"):

    try:
        with engine.connect() as connection:
            customer_df = pd.read_sql(
                text("SELECT * FROM customers"),
                connection
            )

        customer_ids = customer_df["customer_id"]

        model_input = customer_df.drop(
            columns=["customer_id", "churn_90d", "risk_segment"]
        )

        probabilities = final_model.predict_proba(
            final_preprocessor.transform(model_input)
        )[:, 1]

        risk_report = pd.DataFrame({
            "customer_id": customer_ids,
            "churn_probability": probabilities
        })

        risk_report["risk_category"] = pd.cut(
            risk_report["churn_probability"],
            bins=[-0.001, 0.30, final_threshold, 1.001],
            labels=["LOW", "MEDIUM", "HIGH"],
            right=False
        )

        st.session_state["risk_report"] = risk_report

    except Exception as e:
        st.error(f"Prediction error: {e}")


if "risk_report" in st.session_state:

    st.subheader("Customer Churn Risk Results")

    st.dataframe(
        st.session_state["risk_report"],
        use_container_width=True,
        hide_index=True
    )
    st.subheader("Risk Category Distribution")

    risk_summary = (
        st.session_state["risk_report"]["risk_category"]
        .value_counts()
        .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
    )

    st.write(risk_summary)

    # ==========================================
# 2. BUSINESS INSIGHTS AND RECOMMENDATIONS
# ==========================================

st.divider()
st.header("💡 Business Insights and Recommendations")


# 1. Major factors associated with customer churn

st.subheader("1. Major Factors Associated with Customer Churn")

st.markdown("""
The analysis identified the following customer groups with
relatively higher observed churn rates:
""")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Customer Activity**")
    st.metric("LOW Activity Churn Rate", "7.75%")
    st.write("HIGH activity customers: 4.19% churn rate.")

    st.markdown("**Auto-Save Usage**")
    st.metric("Auto-Save Disabled", "5.67%")
    st.write("Auto-save enabled customers: 3.80% churn rate.")

with col2:
    st.markdown("**Employment Type**")
    st.metric("UNEMPLOYED Customers", "5.27%")
    st.write("SALARIED customers: 4.87% churn rate.")

    st.markdown("**App Plan**")
    st.metric("BASIC Plan", "5.17%")
    st.write("PREMIUM plan: 4.16% churn rate.")


# 2. Customer groups needing immediate attention

st.subheader("2. Customer Groups Needing Immediate Attention")

try:
    with engine.connect() as connection:

        priority_groups = pd.read_sql(
            text("""
                SELECT
                    'Customer Activity' AS group_type,
                    customer_activity AS customer_group,
                    COUNT(*) AS total_customers,
                    SUM(churn_90d) AS churned_customers,
                    ROUND(
                        AVG(churn_90d::NUMERIC) * 100, 2
                    ) AS churn_rate
                FROM customers
                GROUP BY customer_activity

                UNION ALL

                SELECT
                    'Employment Type',
                    employment_type,
                    COUNT(*),
                    SUM(churn_90d),
                    ROUND(
                        AVG(churn_90d::NUMERIC) * 100, 2
                    )
                FROM customers
                GROUP BY employment_type

                UNION ALL

                SELECT
                    'App Plan',
                    app_plan,
                    COUNT(*),
                    SUM(churn_90d),
                    ROUND(
                        AVG(churn_90d::NUMERIC) * 100, 2
                    )
                FROM customers
                GROUP BY app_plan

                UNION ALL

                SELECT
                    'Auto-Save Usage',
                    CASE
                        WHEN auto_save_enabled = 0 THEN 'DISABLED'
                        ELSE 'ENABLED'
                    END,
                    COUNT(*),
                    SUM(churn_90d),
                    ROUND(
                        AVG(churn_90d::NUMERIC) * 100, 2
                    )
                FROM customers
                GROUP BY auto_save_enabled

                ORDER BY churn_rate DESC
            """),
            connection
        )

    st.write(
        "The following groups have relatively higher observed "
        "churn rates and should receive attention:"
    )

    st.dataframe(
        priority_groups,
        use_container_width=True,
        hide_index=True
    )

except Exception as e:
    st.error(f"Unable to load priority groups: {e}")


# 3. Personalized Retention Strategies

st.subheader("3. Personalized Retention Strategies")

retention_strategies = {
    "LOW Activity Customers": [
        "Send personalized app engagement notifications.",
        "Introduce weekly savings challenges.",
        "Offer rewards for regular account activity."
    ],

    "Auto-Save Disabled Customers": [
        "Promote automatic savings features.",
        "Provide simple auto-save setup guidance.",
        "Offer personalized savings goal reminders."
    ],

    "UNEMPLOYED Customers": [
        "Provide flexible savings plans.",
        "Offer low-balance account guidance.",
        "Send financial planning and savings tips."
    ],

    "BASIC Plan Customers": [
        "Promote useful premium features.",
        "Offer personalized plan recommendations.",
        "Provide targeted customer engagement campaigns."
    ]
}

for group, strategies in retention_strategies.items():

    with st.expander(group):

        for strategy in strategies:
            st.write(f"• {strategy}")


# 4. Customer Engagement Campaigns

st.subheader("4. Customer Engagement Campaigns")

campaigns = {
    "HIGH RISK": {
        "Campaign": "Immediate Retention Campaign",
        "Actions": "Personalized calls, special retention offers, "
                   "and dedicated customer support."
    },
    "MEDIUM RISK": {
        "Campaign": "Customer Engagement Campaign",
        "Actions": "Savings reminders, monthly engagement messages, "
                   "and personalized financial tips."
    },
    "LOW RISK": {
        "Campaign": "Customer Loyalty Campaign",
        "Actions": "Loyalty rewards, savings milestones, "
                   "and referral programs."
    }
}

for risk, details in campaigns.items():

    with st.expander(risk):

        st.write("**Campaign:**", details["Campaign"])
        st.write("**Recommended Actions:**", details["Actions"])


# 5. Actionable Business Recommendations

st.subheader("5. Actionable Business Recommendations")

st.markdown("""
1. **Prioritize high-risk customers:** Contact customers whose
   predicted churn probability is 74.87% or higher.

2. **Improve customer activity:** Introduce savings challenges,
   reminders and engagement rewards for low-activity customers.

3. **Promote auto-save:** Encourage customers without auto-save
   enabled to activate automatic savings.

4. **Support vulnerable customer groups:** Provide flexible
   savings options and financial guidance to unemployed customers.

5. **Strengthen customer loyalty:** Offer personalized rewards
   and savings milestones to improve customer engagement.

6. **Monitor churn risk regularly:** Generate updated predictions
   and monitor changes in customer risk categories.
""")
