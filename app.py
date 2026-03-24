import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="APL Logistics Intelligence System", layout="wide")
st.title("🚚 APL Logistics Intelligence Dashboard")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    try:
        file_id = "1RyHvfQcwuT-mIA_UVRJtNnPIpN07oKZ-"
        url = f"https://drive.google.com/uc?id={file_id}"
        df = pd.read_csv(url)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

df = load_data()

# STOP execution if data failed
if df is None:
    st.stop()
# -----------------------------
# DATA CLEANING
# -----------------------------
df = df.drop_duplicates()

df = df[
    (df['Days for shipping (real)'] >= 0) &
    (df['Days for shipment (scheduled)'] >= 0)
]

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df['Delay_Gap'] = df['Days for shipping (real)'] - df['Days for shipment (scheduled)']

df['Efficiency_Index'] = df['Days for shipment (scheduled)'] / (df['Days for shipping (real)'] + 1)

# ✅ FIXED LOGIC (On-time includes early deliveries)
def classify(x):
    if x > 0:
        return "Delayed"
    else:
        return "On-time"

df['Delivery_Status_New'] = df['Delay_Gap'].apply(classify)

# -----------------------------
# SIDEBAR FILTERS
# -----------------------------
st.sidebar.header("🔍 Filters")

shipping_mode = st.sidebar.multiselect(
    "Shipping Mode",
    df['Shipping Mode'].unique(),
    default=df['Shipping Mode'].unique()
)

region = st.sidebar.multiselect(
    "Region",
    df['Order Region'].unique(),
    default=df['Order Region'].unique()
)

segment = st.sidebar.multiselect(
    "Customer Segment",
    df['Customer Segment'].unique(),
    default=df['Customer Segment'].unique()
)

filtered_df = df[
    (df['Shipping Mode'].isin(shipping_mode)) &
    (df['Order Region'].isin(region)) &
    (df['Customer Segment'].isin(segment))
]

# -----------------------------
# KPI SECTION
# -----------------------------
st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

on_time = (filtered_df['Delivery_Status_New'] == "On-time").mean() * 100
avg_delay = filtered_df['Delay_Gap'].mean()
late_risk = filtered_df['Late_delivery_risk'].mean() * 100
efficiency = filtered_df['Efficiency_Index'].mean()

col1.metric("On-Time Delivery Rate (%)", f"{on_time:.2f}%")
col2.metric("Average Delivery Delay (Days)", f"{avg_delay:.2f}")
col3.metric("Late Delivery Risk (%)", f"{late_risk:.2f}%")
col4.metric("Shipping Efficiency Index", f"{efficiency:.2f}")

# -----------------------------
# SLA COMPLIANCE
# -----------------------------
st.subheader("📦 SLA Compliance by Shipping Mode")

sla = filtered_df[filtered_df['Delivery_Status_New']=="On-time"] \
    .groupby('Shipping Mode').size() / filtered_df.groupby('Shipping Mode').size()

sla = sla.reset_index(name='SLA_Compliance')

fig_sla = px.bar(sla, x='Shipping Mode', y='SLA_Compliance', color='Shipping Mode')
st.plotly_chart(fig_sla, width='stretch')

# -----------------------------
# DELAY DISTRIBUTION
# -----------------------------
st.subheader("📉 Delay Distribution")

fig_hist = px.histogram(filtered_df, x="Delay_Gap", nbins=50)
st.plotly_chart(fig_hist, width='stretch')

# -----------------------------
# DELAY RISK ANALYSIS
# -----------------------------
st.subheader("⚠️ Delay Risk Analysis")

risk_mode = filtered_df.groupby('Shipping Mode')['Late_delivery_risk'].mean().reset_index()

fig_risk = px.bar(risk_mode, x='Shipping Mode', y='Late_delivery_risk', color='Shipping Mode')
st.plotly_chart(fig_risk, width='stretch')

# -----------------------------
# SHIPPING MODE EFFICIENCY
# -----------------------------
st.subheader("🚚 Shipping Mode Efficiency")

mode_delay = filtered_df.groupby('Shipping Mode')['Delay_Gap'].mean().reset_index()

fig_mode = px.bar(mode_delay, x='Shipping Mode', y='Delay_Gap', color='Shipping Mode')
st.plotly_chart(fig_mode, width='stretch')

# -----------------------------
# GEO HEATMAP
# -----------------------------
st.subheader("🌍 Geographic Delay Visualization")

fig_geo = px.scatter_geo(
    filtered_df,
    lat='Latitude',
    lon='Longitude',
    color='Delay_Gap',
    hover_name='Order Country'
)

st.plotly_chart(fig_geo, width='stretch')

# -----------------------------
# MARKET ANALYSIS
# -----------------------------
st.subheader("🌎 Market Delay Risk")

market = filtered_df.groupby('Market')['Late_delivery_risk'].mean().reset_index()

fig_market = px.bar(market, x='Market', y='Late_delivery_risk', color='Market')
st.plotly_chart(fig_market, width='stretch')

# -----------------------------
# CUSTOMER SEGMENT
# -----------------------------
st.subheader("👥 Customer Segment Impact")

seg = filtered_df.groupby('Customer Segment')['Delay_Gap'].mean().reset_index()

fig_seg = px.bar(seg, x='Customer Segment', y='Delay_Gap', color='Customer Segment')
st.plotly_chart(fig_seg, width='stretch')

# -----------------------------
# PROFIT IMPACT
# -----------------------------
st.subheader("💰 Profit Impact Analysis")

profit = filtered_df.groupby('Delivery_Status_New')['Order Profit Per Order'].mean().reset_index()

fig_profit = px.bar(profit, x='Delivery_Status_New', y='Order Profit Per Order', color='Delivery_Status_New')
st.plotly_chart(fig_profit, width='stretch')

# -----------------------------
# ML MODEL (FINAL CLEAN VERSION)
# -----------------------------
st.subheader("🤖 Root Cause Analysis (ML Feature Importance)")

model_df = df.copy()

# Keep only important columns
keep_cols = [
    'Days for shipping (real)',
    'Days for shipment (scheduled)',
    'Order Item Quantity',
    'Sales',
    'Order Profit Per Order',
    'Late_delivery_risk',
    'Shipping Mode',
    'Customer Segment',
    'Market',
    'Order Region'
]

model_df = model_df[keep_cols]

# Encode categorical variables
model_df = pd.get_dummies(model_df, drop_first=True)

# Split
X = model_df.drop('Late_delivery_risk', axis=1)
y = model_df['Late_delivery_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Feature importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False).head(10)

fig_imp = px.bar(
    importance,
    x='Importance',
    y='Feature',
    orientation='h',
    title="Top Factors Causing Delivery Delays"
)

st.plotly_chart(fig_imp, width='stretch')

# -----------------------------
# EXECUTIVE INSIGHTS
# -----------------------------
st.subheader("📌 Executive Insights")

st.write(f"""
- On-Time Delivery Rate: {on_time:.2f}% indicating operational performance.
- Average Delay: {avg_delay:.2f} days affecting customer satisfaction.
- Late Delivery Risk: {late_risk:.2f}% indicating logistics inefficiencies.
- Certain shipping modes show higher delay frequency.
- Regional bottlenecks identified through geographic visualization.
- ML identifies key drivers influencing delivery delays.
""")

# -----------------------------
# DATA PREVIEW
# -----------------------------
st.subheader("📄 Data Preview")
st.dataframe(filtered_df.head(100))