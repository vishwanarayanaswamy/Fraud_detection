"""
app.py

Live dashboard for the fraud detection pipeline. Connects to Kafka,
classifies each incoming transaction with the trained model, and shows
results updating in real time in the browser.

Run:
    streamlit run app.py
"""

import json
import time

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detection — Live", layout="wide")

# ---------------------------------------------------------- state
if "running" not in st.session_state:
    st.session_state.running = False
    st.session_state.consumer = None
    st.session_state.processed = 0
    st.session_state.frauds = 0
    st.session_state.history = []
    st.session_state.fraud_history = []   # every fraud ever seen, never truncated
    st.session_state.fraud_rate_history = []


@st.cache_resource
def load_model():
    return joblib.load("model/fraud_model.pkl")


# ---------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
bootstrap_servers = st.sidebar.text_input("Bootstrap servers", "localhost:9092")
topic = st.sidebar.text_input("Topic", "transactions")
batch_size = st.sidebar.slider("Messages per refresh", 1, 50, 10)

c1, c2 = st.sidebar.columns(2)
start = c1.button("▶ Start", use_container_width=True)
stop = c2.button("⏹ Stop", use_container_width=True)

if start:
    from kafka import KafkaConsumer

    st.session_state.processed = 0
    st.session_state.frauds = 0
    st.session_state.history = []
    st.session_state.fraud_history = []
    st.session_state.fraud_rate_history = []
    try:
        st.session_state.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset="latest",
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            consumer_timeout_ms=500,
        )
        st.session_state.running = True
    except Exception as e:
        st.error(f"Could not connect to Kafka: {e}")
        st.session_state.running = False

if stop:
    st.session_state.running = False

# ---------------------------------------------------------- header
st.title("🕵️ Real-Time Fraud Detection")
st.caption("Live view of transactions streaming in from Kafka, scored by the trained model.")

status = "🟢 Running" if st.session_state.running else "🔴 Stopped"
st.markdown(f"**Status:** {status}")

m1, m2, m3 = st.columns(3)
m1.metric("Transactions processed", st.session_state.processed)
m2.metric("Fraud flagged", st.session_state.frauds)
rate = (100 * st.session_state.frauds / st.session_state.processed) if st.session_state.processed else 0
m3.metric("Fraud rate", f"{rate:.2f}%")

if st.session_state.fraud_rate_history:
    st.line_chart(pd.DataFrame({"cumulative fraud rate": st.session_state.fraud_rate_history}))

st.subheader("🚨 Fraud Alerts (all, never cleared)")
if st.session_state.fraud_history:
    st.dataframe(pd.DataFrame(st.session_state.fraud_history), use_container_width=True, height=180)
else:
    st.caption("No fraud detected yet.")

st.subheader("Recent transactions (last 100)")
if st.session_state.history:
    df_hist = pd.DataFrame(st.session_state.history)

    def highlight(row):
        return ["background-color: #ffdddd" if row["result"] == "🚨 FRAUD" else "" for _ in row]

    st.dataframe(df_hist.style.apply(highlight, axis=1), use_container_width=True, height=420)
else:
    st.info("No transactions yet. Click ▶ Start, then run `python producer.py` in another terminal.")

# ---------------------------------------------------------- streaming loop
if st.session_state.running and st.session_state.consumer is not None:
    model = load_model()
    n_read = 0
    try:
        for message in st.session_state.consumer:
            txn = message.value
            df = pd.DataFrame([txn])
            if "Class" in df.columns:
                df = df.drop("Class", axis=1)

            prediction = int(model.predict(df)[0])
            st.session_state.processed += 1

            record = {
                "#": st.session_state.processed,
                "amount": round(float(txn.get("Amount", 0)), 2),
                "result": "🚨 FRAUD" if prediction == 1 else "✅ Normal",
            }

            if prediction == 1:
                st.session_state.frauds += 1
                st.session_state.fraud_history.insert(0, record)

            st.session_state.history.insert(0, record)
            st.session_state.history = st.session_state.history[:100]
            st.session_state.fraud_rate_history.append(
                st.session_state.frauds / st.session_state.processed
            )

            n_read += 1
            if n_read >= batch_size:
                break
    except Exception as e:
        st.error(f"Kafka read error: {e}")
        st.session_state.running = False

    time.sleep(0.3)
    st.rerun()
