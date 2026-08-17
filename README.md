# Real-Time Fraud Detection Pipeline

A simple, self-contained data engineering pipeline: transactions stream through
Kafka, get classified live by a trained ML model, and show up in a live web
dashboard.

```
creditcard.csv → producer.py → Kafka ("transactions" topic) → app.py (dashboard)
                                                              → consumer.py (console)
```

## Project structure

```
.
├── docker-compose.yml     # starts Kafka (single node)
├── requirements.txt
├── train_model.py         # trains the model from data/creditcard.csv
├── producer.py             # streams transactions into Kafka
├── consumer.py             # console version: prints fraud alerts live
├── app.py                  # Streamlit dashboard: shows fraud alerts live in the browser
├── data/
│   └── creditcard.csv
└── model/
    └── fraud_model.pkl     # trained model (already included, ready to use)
```

## Setup (run once)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The model is already trained and included at `model/fraud_model.pkl`. If you
want to retrain it yourself:
```bash
python train_model.py
```

## Running the pipeline

Open **3 terminals** in this folder.

**Terminal 1 — start Kafka**
```bash
docker compose up -d
```
Wait ~10 seconds for it to finish starting up.

**Terminal 2 — start the dashboard**
```bash
streamlit run app.py
```
This opens in your browser. Click **▶ Start** in the sidebar (it will just say
"Running, 0 processed" until you start the producer — that's expected).

**Terminal 3 — start the producer**
```bash
python producer.py
```
This streams 1000 real transactions from the dataset into Kafka. Watch the
dashboard update live as they arrive, with fraud transactions highlighted in
red.

To stop everything: `Ctrl+C` in each terminal, then `docker compose down`.

## Notes

- Click **Start** in the dashboard *before* running the producer. Kafka only
  delivers new messages to a freshly-connected consumer — anything sent
  earlier gets missed.
- `consumer.py` is a plain console alternative if you just want to see
  fraud/normal printed in the terminal instead of the dashboard.
- If `producer.py` or `app.py` can't connect, make sure `docker ps` shows the
  `kafka` container as `Up`, and give it a few more seconds after starting.

## Model performance (held-out test set)

| Metric | Value |
|---|---|
| Accuracy | 99.96% |
| Precision (fraud) | 0.94 |
| Recall (fraud) | 0.82 |
| ROC-AUC | 0.963 |
