# 🕵️ Real-Time Credit Card Fraud Detection Pipeline

An end-to-end streaming data pipeline: credit card transactions are pushed into **Apache Kafka**, scored live by a trained **Random Forest** model, and displayed on a real-time **Streamlit** dashboard where fraudulent transactions are flagged instantly.

```
creditcard.csv ──► producer.py ──► Kafka ("transactions" topic) ──┬──► app.py       (Streamlit live dashboard)
                                                                  └──► consumer.py  (console alerts)
```

---

## ✨ Features

- **Streaming ingestion** – a producer replays real transactions into a Kafka topic to simulate live traffic
- **Live ML scoring** – each incoming transaction is classified as *Normal* or *Fraud* by a pre-trained Random Forest
- **Real-time dashboard** – processed count, fraud count, running fraud rate, cumulative fraud-rate chart, a permanent fraud-alert table and a highlighted table of the last 100 transactions
- **Console consumer** – lightweight alternative that prints fraud alerts in the terminal
- **Reproducible training** – `train_model.py` retrains the model and exports evaluation plots (confusion matrix, ROC curve, feature importance)
- **One-command Kafka** – single-node Kafka (KRaft mode, no ZooKeeper) via Docker Compose

---

## 🧱 Tech Stack

| Component | Technology |
|---|---|
| Message broker | Apache Kafka (Docker, KRaft mode) |
| Streaming client | kafka-python |
| ML model | scikit-learn `RandomForestClassifier` |
| Dashboard | Streamlit |
| Data handling | pandas, joblib |
| Plots (training) | matplotlib |

---

## 📊 Dataset

The pipeline uses the public **Credit Card Fraud Detection** dataset from the ULB Machine Learning Group:
👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

| Property | Value |
|---|---|
| Transactions | 284,807 |
| Columns | 31 – `Time`, `V1`–`V28` (PCA-anonymised features), `Amount`, `Class` |
| Fraud cases | 492 (**0.1727 %** – highly imbalanced) |
| Missing values | None |

> The CSV (~150 MB) is **not included** in this repository (it is in `.gitignore`). Download it and place it at `data/creditcard.csv` before training or streaming.

---

## 🧠 Model

| Setting | Value |
|---|---|
| Algorithm | Random Forest (`n_estimators=100`, `random_state=42`) |
| Features | 30 (`Time`, `V1`–`V28`, `Amount`) |
| Split | 80 / 20 stratified (227,845 train / 56,962 test) |
| Saved model | `model/fraud_model.pkl` (included, ready to use) |

**Performance on the held-out test set**

| Metric | Value |
|---|---|
| Accuracy | 99.96 % |
| Precision (fraud) | 0.94 |
| Recall (fraud) | 0.82 |
| ROC-AUC | 0.963 |

Because only ~0.17 % of transactions are fraud, accuracy is misleading on its own – precision, recall and ROC-AUC on the fraud class are the metrics that matter. Run `python train_model.py` to reproduce the numbers and generate the plots.

---

## 🗂 Project Structure

```
.
├── docker-compose.yml        # Single-node Kafka broker
├── requirements.txt          # Python dependencies
├── train_model.py            # Trains the model, saves it + evaluation plots
├── producer.py               # Streams transactions into Kafka
├── consumer.py               # Console consumer: prints fraud / normal live
├── app.py                    # Streamlit live dashboard
├── data_exploration.ipynb   # EDA and model prototyping notebook
├── data/
│   └── creditcard.csv        # ← download separately (not in repo)
├── model/
│   └── fraud_model.pkl       # Trained model (included)
└── results/                  # Created by train_model.py (confusion matrix, ROC, feature importance PDFs)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Docker Desktop (or Docker Engine + Compose plugin)

### 1. Clone and install

```bash
git clone https://github.com/vishwanarayanaswamy/Fraud_detection.git
cd Fraud_detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in a new `data/` folder:

```
data/creditcard.csv
```

### 3. (Optional) Retrain the model

A trained model is already included. To retrain and regenerate the evaluation plots in `results/`:

```bash
python train_model.py
```

---

## ▶️ Running the Pipeline

Open **three terminals** in the project folder.

**Terminal 1 – start Kafka**
```bash
docker compose up -d
```
Wait ~10 seconds for the broker to be ready (`docker ps` should show the `kafka` container as `Up`).

**Terminal 2 – start the dashboard**
```bash
streamlit run app.py
```
Click **▶ Start** in the sidebar. It will show *Running, 0 processed* until the producer starts – that is expected.

**Terminal 3 – start the producer**
```bash
python producer.py
```
Transactions now stream into Kafka and the dashboard updates live, with fraud rows highlighted in red.

**Stop everything:** `Ctrl+C` in each terminal, then `docker compose down`.

### Console alternative

Prefer the terminal to the browser? Run the console consumer instead of the dashboard:
```bash
python consumer.py
```

---

## ⚙️ Configuration

**Producer** (`python producer.py --help`)

| Argument | Default | Description |
|---|---|---|
| `--data` | `data/creditcard.csv` | Path to the dataset |
| `--topic` | `transactions` | Kafka topic |
| `--bootstrap-servers` | `localhost:9092` | Kafka address |
| `--n` | `1000` | Number of transactions to stream |
| `--delay` | `0.2` | Seconds between messages |

Example: `python producer.py --n 20000 --delay 0.01`

**Consumer** – `--model`, `--topic`, `--bootstrap-servers`
**Dashboard** – bootstrap servers, topic and messages-per-refresh are set in the sidebar.

---

## 🔍 How It Works

1. **Producer** samples random transactions from the dataset and sends each one as JSON to the `transactions` Kafka topic.
2. **Consumer / Dashboard** subscribes to the topic, drops the `Class` label from each message, and calls `model.predict()` on the remaining 30 features.
3. Results are shown live: counters, cumulative fraud rate, an ever-growing fraud-alert table and the latest 100 transactions.

---

## 📝 Notes & Troubleshooting

- **Click Start before running the producer.** Consumers use `auto_offset_reset="latest"`, so messages sent before the consumer connects are missed.
- **Fraud is rare.** With only ~0.17 % fraud, a 1,000-transaction sample contains just a handful of fraud cases. Use a larger `--n` (e.g. `20000`) to see more alerts.
- **Connection errors:** confirm the `kafka` container is `Up` and wait a few more seconds after `docker compose up`.
- The producer uses a fixed random seed (`42`), so it replays the same sample on every run.

---

## ⚠️ Limitations

- Transactions are replayed from a static dataset rather than a real payment system.
- The model is trained without class-imbalance handling (no resampling, class weights or threshold tuning); recall for fraud is 0.82.
- `Time` is used as a raw feature, which may not generalise to real production data.
- Single-node Kafka with no persistence configuration – suitable for demos, not production.
- Dashboard state is held in memory and resets when the session is restarted.

---

## 🔮 Future Improvements

- Handle class imbalance (SMOTE, class weights) and tune the decision threshold for higher recall
- Compare models (XGBoost, LightGBM, Isolation Forest) with cross-validation
- Show fraud probability and model confidence on the dashboard
- Persist scored transactions to a database for later analysis
- Containerise the producer and dashboard with Docker Compose
- Add automated tests and CI

---

## 👤 Author

**Vishwa Narayanaswamy**
MSc Data Science, University of Europe for Applied Sciences
GitHub: [@vishwanarayanaswamy](https://github.com/vishwanarayanaswamy)

Dataset credit: ULB Machine Learning Group – *Credit Card Fraud Detection* (Kaggle).
