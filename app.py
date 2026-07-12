"""
Sales Forecasting & Demand Intelligence Dashboard
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"] = pd.to_datetime(df["Ship Date"])
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    return df


@st.cache_data
def get_monthly_series(df, category=None, region=None):
    sub = df.copy()
    if category and category != "All":
        sub = sub[sub["Category"] == category]
    if region and region != "All":
        sub = sub[sub["Region"] == region]
    ts = sub.set_index("Order Date").resample("ME")["Sales"].sum().asfreq("ME")
    return ts.fillna(ts.mean())


@st.cache_data
def run_sarima_forecast(ts, steps=3):
    train_ts = ts.iloc[:-steps] if len(ts) > steps + 6 else ts
    test_ts = ts.iloc[-steps:] if len(ts) > steps + 6 else None
    model = SARIMAX(train_ts, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12),
                     enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    forecast_full = fit.get_forecast(steps=steps)
    pred = forecast_full.predicted_mean
    ci = forecast_full.conf_int()

    mae = rmse = None
    if test_ts is not None and len(test_ts) == steps:
        mae = mean_absolute_error(test_ts, pred)
        rmse = np.sqrt(mean_squared_error(test_ts, pred))
    return pred, ci, mae, rmse


df = load_data()

st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", [
    "Sales Overview",
    "Forecast Explorer",
    "Anomaly Report",
    "Product Demand Segments",
])

# ============================================================
# PAGE 1 — SALES OVERVIEW
# ============================================================
if page == "Sales Overview":
    st.title("📈 Sales Overview Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        regions = ["All"] + sorted(df["Region"].unique().tolist())
        sel_region = st.selectbox("Filter by Region", regions)
    with col2:
        cats = ["All"] + sorted(df["Category"].unique().tolist())
        sel_cat = st.selectbox("Filter by Category", cats)

    filtered = df.copy()
    if sel_region != "All":
        filtered = filtered[filtered["Region"] == sel_region]
    if sel_cat != "All":
        filtered = filtered[filtered["Category"] == sel_cat]

    total_sales = filtered["Sales"].sum()
    avg_order = filtered["Sales"].mean()
    n_orders = filtered["Order ID"].nunique() if "Order ID" in filtered.columns else len(filtered)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Sales", f"${total_sales:,.0f}")
    m2.metric("Avg Order Value", f"${avg_order:,.2f}")
    m3.metric("Number of Orders", f"{n_orders:,}")

    st.subheader("Total Sales by Year")
    yearly = filtered.groupby("Year")["Sales"].sum().reset_index()
    fig_year = px.bar(yearly, x="Year", y="Sales", text_auto=".2s")
    st.plotly_chart(fig_year, use_container_width=True)

    st.subheader("Monthly Sales Trend")
    monthly = filtered.set_index("Order Date").resample("ME")["Sales"].sum().reset_index()
    fig_trend = px.line(monthly, x="Order Date", y="Sales", markers=True)
    st.plotly_chart(fig_trend, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sales by Region")
        by_region = df.groupby("Region")["Sales"].sum().reset_index()
        st.plotly_chart(px.pie(by_region, names="Region", values="Sales", hole=0.4), use_container_width=True)
    with c2:
        st.subheader("Sales by Category")
        by_cat = df.groupby("Category")["Sales"].sum().reset_index()
        st.plotly_chart(px.pie(by_cat, names="Category", values="Sales", hole=0.4), use_container_width=True)

# ============================================================
# PAGE 2 — FORECAST EXPLORER
# ============================================================
elif page == "Forecast Explorer":
    st.title("🔮 Forecast Explorer")

    dim_type = st.selectbox("Forecast by", ["Category", "Region"])
    if dim_type == "Category":
        options = ["All"] + sorted(df["Category"].unique().tolist())
        selected = st.selectbox("Select Category", options)
        ts = get_monthly_series(df, category=selected)
    else:
        options = ["All"] + sorted(df["Region"].unique().tolist())
        selected = st.selectbox("Select Region", options)
        ts = get_monthly_series(df, region=selected)

    horizon = st.select_slider("Forecast horizon (months ahead)", options=[1, 2, 3], value=3)

    with st.spinner("Fitting SARIMA model..."):
        pred, ci, mae, rmse = run_sarima_forecast(ts, steps=horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=ts.values, name="Actual", mode="lines"))
    fig.add_trace(go.Scatter(x=pred.index, y=pred.values, name="Forecast", mode="lines+markers",
                              line=dict(color="firebrick")))
    fig.add_trace(go.Scatter(
        x=list(ci.index) + list(ci.index[::-1]),
        y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
        fill="toself", fillcolor="rgba(255,0,0,0.15)", line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Interval"
    ))
    fig.update_layout(title=f"{horizon}-Month Forecast — {selected}", xaxis_title="Date", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast values")
    forecast_table = pd.DataFrame({"Date": pred.index.strftime("%Y-%m"), "Forecasted Sales": pred.values.round(2)})
    st.dataframe(forecast_table, use_container_width=True)

    st.subheader("Model Accuracy (on last known holdout)")
    if mae is not None:
        c1, c2 = st.columns(2)
        c1.metric("MAE", f"${mae:,.2f}")
        c2.metric("RMSE", f"${rmse:,.2f}")
    else:
        st.info("Not enough history in this segment to compute a holdout accuracy score.")

# ============================================================
# PAGE 3 — ANOMALY REPORT
# ============================================================
elif page == "Anomaly Report":
    st.title("🚨 Anomaly Report")

    weekly = df.set_index("Order Date").resample("W")["Sales"].sum().reset_index()
    weekly.columns = ["Week", "Sales"]

    contamination = st.slider("Sensitivity (expected anomaly fraction)", 0.02, 0.15, 0.05, 0.01)

    iso = IsolationForest(contamination=contamination, random_state=42)
    weekly["anomaly"] = iso.fit_predict(weekly[["Sales"]])
    weekly["flag"] = weekly["anomaly"] == -1

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly["Week"], y=weekly["Sales"], mode="lines", name="Weekly Sales"))
    flagged = weekly[weekly["flag"]]
    fig.add_trace(go.Scatter(x=flagged["Week"], y=flagged["Sales"], mode="markers",
                              marker=dict(color="red", size=10), name="Anomaly"))
    fig.update_layout(title="Weekly Sales with Detected Anomalies", xaxis_title="Week", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomaly Weeks")
    display_tbl = flagged[["Week", "Sales"]].sort_values("Sales", ascending=False).copy()
    display_tbl["Week"] = display_tbl["Week"].dt.strftime("%Y-%m-%d")
    display_tbl["Sales"] = display_tbl["Sales"].round(2)
    st.dataframe(display_tbl, use_container_width=True)
    st.caption(f"{len(flagged)} anomalous weeks flagged out of {len(weekly)} total weeks.")

# ============================================================
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ============================================================
elif page == "Product Demand Segments":
    st.title("🧩 Product Demand Segments")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    sub_features = []
    for subcat in df["Sub-Category"].unique():
        sc_df = df[df["Sub-Category"] == subcat]
        monthly_sc = sc_df.set_index("Order Date").resample("ME")["Sales"].sum()
        total_vol = monthly_sc.sum()
        yearly_totals = sc_df.groupby("Year")["Sales"].sum().sort_index()
        yoy_growth = yearly_totals.pct_change().mean()
        volatility = monthly_sc.std()
        avg_order_value = sc_df["Sales"].mean()
        sub_features.append([subcat, total_vol, yoy_growth if not np.isnan(yoy_growth) else 0,
                              volatility, avg_order_value])

    feat_df = pd.DataFrame(sub_features, columns=["SubCategory", "TotalVolume", "YoYGrowth",
                                                     "Volatility", "AvgOrderValue"]).fillna(0)

    n_clusters = st.slider("Number of clusters (K)", 2, 6, 4)

    X = feat_df[["TotalVolume", "YoYGrowth", "Volatility", "AvgOrderValue"]]
    X_scaled = StandardScaler().fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    feat_df["Cluster"] = kmeans.fit_predict(X_scaled)

    cluster_summary = feat_df.groupby("Cluster")[["TotalVolume", "YoYGrowth", "Volatility"]].mean()
    used = set()
    label_map = {}

    # 1. High Volume, Stable Demand — best combined (high volume + low volatility)
    score_stable = cluster_summary["TotalVolume"].rank(ascending=False) \
                 + cluster_summary["Volatility"].rank(ascending=True)
    c_stable = score_stable.idxmin()
    label_map[c_stable] = "High Volume, Stable Demand"
    used.add(c_stable)

    # 2. Low Volume, High Volatility — best combined (low volume + high volatility)
    rem = cluster_summary.drop(index=list(used))
    score_lowhigh = rem["TotalVolume"].rank(ascending=True) \
                  + rem["Volatility"].rank(ascending=False)
    c_lowhigh = score_lowhigh.idxmin()
    label_map[c_lowhigh] = "Low Volume, High Volatility"
    used.add(c_lowhigh)

    # 3. Growing Demand — highest YoY growth among remaining
    rem2 = cluster_summary.drop(index=list(used))
    c_growing = rem2["YoYGrowth"].idxmax()
    label_map[c_growing] = "Growing Demand"
    used.add(c_growing)

    # 4. Declining Demand — the last remaining cluster
    for c in cluster_summary.index:
        if c not in used:
            label_map[c] = "Declining Demand"
    feat_df["ClusterLabel"] = feat_df["Cluster"].map(label_map)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    feat_df["PC1"], feat_df["PC2"] = coords[:, 0], coords[:, 1]

    fig = px.scatter(feat_df, x="PC1", y="PC2", color="ClusterLabel", text="SubCategory",
                      title="Product Sub-Category Demand Clusters (PCA)", size_max=15)
    fig.update_traces(textposition="top center", marker=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(feat_df[["SubCategory", "ClusterLabel", "TotalVolume", "YoYGrowth", "Volatility"]]
                 .sort_values("ClusterLabel").round(2), use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Sales Forecasting & Demand Intelligence System · Internship Project")
