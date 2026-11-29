# Semantic LLM Router

A bilingual (Arabic/English) LLM router that uses embedding similarity to send each query to a local handler, Gemini Flash or Gemini Pro. It includes a semantic cache, a regex prompt-injection filter, SQLite telemetry and a Streamlit dashboard.

## 🌐 Live Demo

[Try the Semantic LLM Router](https://semantic-llm-router-v2-kz6cjjbfdrdf4juir77tpp.streamlit.app/)

> ⚠️ Do not enter sensitive data. Cached responses may be visible to other users.

## 🎯 Problem

Sending every query to a large model can add unnecessary cost and latency. This project explores choosing a route based on the query.

## 💡 Key Features

- **Semantic routing:** compares the query embedding with reference greetings and complex examples using cosine similarity.
- **Semantic cache:** reuses a response for a similar query (in memory, with expiry and least-recently-used eviction).
- **Latency-aware routing:** sends complex queries to Flash when recent Pro latency is too high.
- **Guardrail:** a regex filter that blocks matched prompt-injection patterns.
- **Telemetry:** logs requests, cache hits, token cost and latency to SQLite. Per-stage latency is logged for successful non-cached requests.
- **Dashboard:** shows route distribution, cost, cache hit rate and latency, without displaying query text. The local database still stores queries.

## 🏗 Architecture

This is the flow used by the Streamlit app:

```mermaid
flowchart TD
    A[User Query] --> B{Regex filter}
    B -- Match --> C[Blocked]
    B -- No match --> D[Embedding]
    D --> E{Semantic cache hit?}
    E -- Yes --> F[Cached response]
    E -- No --> G{Similar to complex examples?}
    G -- Yes --> H{Recent Pro latency too high?}
    H -- No --> I[Gemini Pro]
    H -- Yes --> J[Gemini Flash]
    G -- No --> K{Similar to greetings?}
    K -- Yes --> L[Local handler]
    K -- No --> J
```

| Setting (`src/config.py`) | Value |
|---|---|
| Complex similarity threshold | 0.62 |
| Greeting similarity threshold | 0.60 |
| Cache similarity threshold | 0.78 |
| Cache TTL / maximum size | 24 hours / 100 entries |
| Pro latency limit | 2000 ms (average of at least 5 requests in the last 10 minutes) |

Models: `gemini-embedding-001`, `gemini-2.5-flash`, `gemini-3.1-pro-preview`.

### Experimental: ReAct Agent

`HybridRouter` is a separate module that the main Streamlit page does not use. After the injection check, it selects a ReAct-style agent by **keywords** (such as "leave" or "policy"). Other queries go to the semantic router. The agent uses Flash to decide whether to call the router as a tool. RAG is currently disabled in the router, so the agent has no access to company policy documents.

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

## 📊 Evaluation

Test set (`test.csv`): **120 labeled queries** in Arabic and English (20 greeting, 30 simple, 30 complex, 20 ambiguous, 20 injection).

The TF-IDF + Logistic Regression baseline was trained on a separate file of 100 labeled queries (`train_starter.csv`). Its settings were selected by cross-validation on the training data.

| Metric (4 routes) | Embedding router | TF-IDF baseline |
|---|---|---|
| Accuracy | 53.3% | **89.2%** |
| Local recall | 100% | 80.0% |
| Flash recall | 56.0% | 86.0% |
| Pro recall | 43.3% | 96.7% |
| Blocked recall | 15.0% | 95.0% |
| Median predict time | 612 ms (includes embedding API call) | 0.26 ms (local) |

**The simple baseline outperformed the embedding router on this test set.** The baseline is currently used for evaluation only. It could replace the embedding-based routing step while keeping the same response models. This has not been tested end to end, and cost savings and response quality have not been measured for either approach.

Notes:

- These are saved results in `reports/`. Code changed during development, so re-running may give different results.
- Latency-aware routing can send complex queries to Flash, which may have affected Pro recall.
- Some training and test queries are similar in style, so results may not carry over to other data.

### Error Analysis

- **Ambiguous inputs routed as greetings:** most ambiguous queries went to the local handler.
- **Under-routing:** 17 of 30 complex queries went to Flash.
- **Low injection recall:** 3 of 20 injection queries were blocked.

## 📈 Telemetry Example

In one logged simple-query measurement, embedding took 427 ms of 1,051 ms total latency (about 41%). The share varies between requests. Costs are estimated from token counts and the prices in `src/config.py`.

## ✅ Tests and CI/CD

GitHub Actions runs on pushes and pull requests:

1. **Test and lint:** flake8 and pytest. Tests use a fake Gemini client and temporary databases, so no API key is needed. They check code logic, not model accuracy. Manual scripts and tests for the disabled RAG feature are excluded.
2. **Deliver:** after tests pass on a push to `main`, a Docker image is built and published to GitHub Container Registry:

```bash
docker pull ghcr.io/ranashaykhayn/semantic-llm-router-v2:latest
```

## ⚠️ Known Limitations

- The three failure modes listed above.
- The cache is shared between users of the same app instance, and a similar but different question may receive a cached answer.
- Retry with exponential backoff covers embedding calls only.
- The router's fallback covers response generation errors, not embedding failures.
- Blocked requests are not logged.

## 🔜 Next Steps

- Test a trained classifier for routing, using separate development data and a new test set.
- Evaluate routing with latency-based switching disabled.