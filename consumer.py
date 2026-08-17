"""
consumer.py

Subscribes to the "transactions" Kafka topic, loads the trained fraud
model, and classifies each transaction as it arrives. Prints results to
the console. (For a visual dashboard, use app.py instead.)

Run:
    python consumer.py
"""

import argparse
import json

import joblib
import pandas as pd
from kafka import KafkaConsumer

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="model/fraud_model.pkl")
parser.add_argument("--topic", default="transactions")
parser.add_argument("--bootstrap-servers", default="localhost:9092")
args = parser.parse_args()

print("Loading model...")
model = joblib.load(args.model)

consumer = KafkaConsumer(
    args.topic,
    bootstrap_servers=args.bootstrap_servers,
    auto_offset_reset="latest",
    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
)
print("Consumer started. Waiting for transactions...\n")

processed, frauds = 0, 0
for message in consumer:
    transaction = message.value
    df = pd.DataFrame([transaction])
    if "Class" in df.columns:
        df = df.drop("Class", axis=1)

    prediction = model.predict(df)[0]
    processed += 1

    if prediction == 1:
        frauds += 1
        print(f"🚨 FRAUD DETECTED   (#{processed})")
    else:
        print(f"✅ Normal            (#{processed})")

    if processed % 50 == 0:
        print(f"--- processed {processed}, fraud flagged {frauds} ---")
