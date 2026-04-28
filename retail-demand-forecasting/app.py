import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Retail AI Dashboard", layout="wide")

st.title("🧠 AI Retail Intelligence Dashboard")

# -------------------------
# LOAD DATA
# -------------------------
try:
    df = pd.read_csv("Walmart.csv")
except:
    st.error("❌ Walmart.csv not found")
    st.stop()

# Fix date
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Feature engineering
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['weekday'] = df['Date'].dt.weekday

# Rename columns
df.rename(columns={
    'Store': 'store',
    'Weekly_Sales': 'actual'
}, inplace=True)

# Create meaningful features (IMPORTANT)
df['item'] = df['store'] * 10
df['promo'] = (df['Holiday_Flag'] > 0).astype(int)
df['price'] = df['Temperature']

# -------------------------
# LOAD MODEL
# -------------------------
try:
    model = joblib.load("model.pkl")
except:
    st.error("❌ model.pkl not found. Run model.py first")
    st.stop()

explainer = shap.TreeExplainer(model)

# -------------------------
# SIDEBAR FILTER
# -------------------------
st.sidebar.header("🔍 Filter")

store_filter = st.sidebar.selectbox(
    "Select Store",
    sorted(df['store'].unique())
)

filtered_df = df[df['store'] == store_filter]

# -------------------------
# DEMAND TREND
# -------------------------
st.subheader("📈 Demand Trend")

fig = px.line(
    filtered_df,
    x="Date",
    y="actual",
    title="Sales Trend"
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------
# PREDICTION SECTION
# -------------------------
st.subheader("🎯 Predict Demand")

col1, col2 = st.columns(2)

with col1:
    store_input = st.selectbox("Store", sorted(df['store'].unique()))
    item_input = st.number_input("Item ID", min_value=1, step=1, value=10)
    promo_input = st.selectbox("Promotion", [0, 1])

with col2:
    price_input = st.number_input("Price Factor", min_value=1, value=20)
    date_input = st.date_input("Select Date")

# Extract date features
day = date_input.day
month = date_input.month
weekday = date_input.weekday()

# -------------------------
# PREDICTION BUTTON
# -------------------------
if st.button("🚀 Predict Demand"):

    input_data = [[store_input, item_input, promo_input, price_input, day, month, weekday]]
    prediction = model.predict(input_data)[0]

    st.success(f"📦 Predicted Demand: {round(prediction, 2)}")

    # -------------------------
    # EXPLAINABLE AI (SHAP)
    # -------------------------
    st.subheader("🔍 Why this prediction?")

    input_df = pd.DataFrame(input_data, columns=[
        'store','item','promo','price','day','month','weekday'
    ])

    # Rename for display
    display_names = {
        'store': 'Store',
        'item': 'Product',
        'promo': 'Promotion',
        'price': 'Pricing Factor',
        'day': 'Day',
        'month': 'Month',
        'weekday': 'Weekday'
    }

    shap_values = explainer.shap_values(input_df)

    fig, ax = plt.subplots()
    shap.bar_plot(shap_values[0], feature_names=[display_names[col] for col in input_df.columns])
    st.pyplot(fig)

    # -------------------------
    # SMART RECOMMENDATION
    # -------------------------
    st.subheader("💡 Smart Recommendation")

    feature_impact = dict(zip(input_df.columns, shap_values[0]))
    top_feature = max(feature_impact, key=lambda x: abs(feature_impact[x]))

    readable_feature = display_names[top_feature]

    if prediction > df['actual'].mean():
        st.success(f"📈 High demand influenced by **{readable_feature}**")
        st.info("👉 Increase stock for this scenario")
    else:
        st.warning("📉 Demand is moderate")
        st.info("👉 Maintain regular inventory")

    # -------------------------
    # PROFIT INSIGHT
    # -------------------------
    st.subheader("💰 Profit Insight")

    best_store = df.groupby('store')['actual'].mean().idxmax()

    st.success(f"🏬 Best Performing Store: {best_store}")
    st.info("👉 Focus marketing and inventory here")