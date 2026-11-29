# Semantic LLM Router with ReAct Agent

A bilingual (Arabic/English), cost-aware routing system that directs queries to a local handler or one of two Gemini tiers (Flash or Pro), with a regex-based prompt-injection filter.

## 🌐 Live Demo

[Try the Semantic LLM Router](https://semantic-llm-router-v2-kz6cjjbfdrdf4juir77tpp.streamlit.app/)

## 🎯 Problem

Sending every query to a large model can add unnecessary cost and latency. Simple queries, such as greetings or basic questions, usually do not need complex reasoning. This project routes each query based on what it needs.

## 💡 Key Features

1. **Semantic Router:** uses embeddings and cosine similarity to select a route.
2. **Guardrails:** a regex filter that blocks matched prompt-injection patterns. It does not catch all attacks.
3. **ReAct Agent:** for complex queries, the agent reasons, uses the router as a tool, and observes the result before answering.
4. **Hybrid Routing:** combines direct routing for simple queries with the agent for complex ones.
5. **Telemetry:** logs per-stage latency (embedding, routing, generation) and API cost to SQLite.
6. **Docker:** the application is containerized.

## 🏗 Architecture

```mermaid
flowchart TD
    A[User Query] --> B{Guardrails}
    B -- Injection detected --> C[Block]
    B -- Passed --> D{Hybrid Router}
    D -- Simple --> E[Flash Model]
    D -- Complex --> F[ReAct Agent]
    F --> G[Tool: Router]
    G --> E
    F --> H[Pro Model]
    E --> I[Response]
    H --> I
    I --> J[(SQLite Telemetry)]
```

## 🚀 Getting Started

**Prerequisites:** Git, Docker and a Gemini API key.

1. Clone the repository:

```bash
git clone https://github.com/RanaShaykhayn/semantic-llm-router-v2.git
cd semantic-llm-router-v2
```

2. Create a `.env` file in the project folder (never commit it):

```text
GEMINI_API_KEY=your_api_key_here
```

3. Build and run:

```bash
docker build -t semantic-router .
docker run --env-file .env -p 8501:8501 semantic-router
```

4. Open http://localhost:8501

## 📊 Telemetry Findings

| Query type | Model | Logged cost per request (USD) |
|---|---|---|
| Simple | Flash | $0.0000199 |
| Complex | Pro | $0.0053405 |

These figures compare different query types, so they do not measure total savings.

In a logged simple-query measurement, embedding took 427 ms of 1,051 ms total latency (about 41%). This makes the embedding step a target for optimization.

## 🧪 Evaluation

- **Dataset:** labeled Arabic and English queries (`train_starter.csv`, `test.csv`).
- **Baseline:** TF-IDF + Logistic Regression (`Eval_tfidf_baseline.py`).
- **Metrics:** accuracy, precision, recall, F1-score and confusion matrix, saved in `reports/`.
- **Unit tests:** pytest validates telemetry logic, for example that data older than 10 minutes is ignored.

## ⚠️ Known Limitations

Error analysis exposed three failure modes:

- Ambiguous inputs routed as greetings.
- Under-routing of complex queries.
- Low prompt-injection recall.