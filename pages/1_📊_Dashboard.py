import sqlite3

import pandas as pd
import streamlit as st

from src.database import db_path, init_db

USD_TO_SAR = 3.75
STAGES = ["preprocess_ms", "embedding_ms", "cache_ms", "routing_ms", "generation_ms"]
# Never show user queries or raw error messages
SAFE_COLUMNS = [
    "created_at", "predicted_route", "was_cache_hit", "input_tokens",
    "output_tokens", "real_cost", "latency_ms",
] + STAGES

LABELS = {
    "ar": {
        "title": "📊 لوحة نتائج الراوتر", "total_queries": "الطلبات المسجلة",
        "cache_hit_rate": "نسبة إصابة الكاش", "total_cost": "إجمالي التكلفة المسجلة",
        "route_distribution": "توزيع المسارات", "avg_cost_per_route": "متوسط التكلفة لكل مسار",
        "latency_per_route": "متوسط الزمن لكل مسار (ms)",
        "latency_per_stage": "متوسط الزمن لكل مرحلة (ms)",
        "full_log": "السجل (بدون نصوص الأسئلة)", "no_data": "لا توجد بيانات بعد",
    },
    "en": {
        "title": "📊 Router Results Dashboard", "total_queries": "Logged Requests",
        "cache_hit_rate": "Cache Hit Rate", "total_cost": "Total Logged Cost",
        "route_distribution": "Route Distribution", "avg_cost_per_route": "Avg Cost per Route",
        "latency_per_route": "Avg Latency per Route (ms)",
        "latency_per_stage": "Avg Latency per Stage (ms)",
        "full_log": "Log (query text hidden)", "no_data": "No data yet",
    },
}

lang = st.sidebar.selectbox("Language / اللغة", ["ar", "en"])
currency = st.sidebar.selectbox("Currency / العملة", ["USD", "SAR"])
t = LABELS[lang]
st.title(t["title"])

init_db()
conn = sqlite3.connect(db_path)
df = pd.read_sql_query(f"SELECT {', '.join(SAFE_COLUMNS)} FROM query_logs", conn)
conn.close()

if df.empty:
    st.warning(t["no_data"])
    st.stop()

numeric = ["real_cost", "latency_ms"] + STAGES
df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")

rate = USD_TO_SAR if currency == "SAR" else 1
symbol = "SAR " if currency == "SAR" else "$"
df["display_cost"] = df["real_cost"] * rate

col1, col2, col3 = st.columns(3)
col1.metric(t["total_queries"], len(df))
col2.metric(t["cache_hit_rate"], f"{df['was_cache_hit'].fillna(0).mean() * 100:.1f}%")
col3.metric(t["total_cost"], f"{symbol}{df['display_cost'].sum():.5f}")

st.subheader(t["route_distribution"])
st.bar_chart(df["predicted_route"].value_counts())

st.subheader(t["avg_cost_per_route"])
st.bar_chart(df.groupby("predicted_route")["display_cost"].mean().dropna())

st.subheader(t["latency_per_route"])
st.bar_chart(df.groupby("predicted_route")["latency_ms"].mean().dropna())

stage_means = df[STAGES].mean().dropna()
if not stage_means.empty:
    st.subheader(t["latency_per_stage"])
    st.bar_chart(stage_means)

st.subheader(t["full_log"])
st.dataframe(df.drop(columns="display_cost"))