"""
producer.py

Reads transactions from data/creditcard.csv and streams them into the
Kafka topic "transactions", one at a time, to simulate live traffic.

Run:
    python producer.py
    python producer.py --n 2000 --delay 0.05
"""

import argparse
import json
import time

import pandas as pd
from kafka import KafkaProducer

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/creditcard.csv")
parser.add_argument("--topic", default="transactions")
parser.add_argument("--bootstrap-servers", default="localhost:9092")
parser.add_argument("--n", type=int, default=1000, help="number of transactions to stream")
parser.add_argument("--delay", type=float, default=0.2, help="seconds between messages")
args = parser.parse_args()

print("Loading dataset...")
df = pd.read_csv(args.data)
sample = df.sample(args.n, random_state=42)

print(f"Connecting to Kafka at {args.bootstrap_servers} ...")
producer = KafkaProducer(
    bootstrap_servers=args.bootstrap_servers,
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)
print("Producer connected. Streaming transactions...")

for i, (_, row) in enumerate(sample.iterrows(), start=1):
    producer.send(args.topic, row.to_dict())
    if i % 50 == 0:
        print(f"Sent {i}/{args.n} transactions")
    time.sleep(args.delay)

producer.flush()
print(f"Done. Sent {args.n} transactions to topic '{args.topic}'.")
