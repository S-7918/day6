# FAQ Semantic Search (Embeddings & Vector Search)

A semantic search system over a 50-entry FAQ dataset that retrieves relevant answers by meaning rather than exact keyword matching, evaluated using **Hit Rate@3** (without LLM integration).

## Overview & Core Concepts

- **Embeddings:** Dense vector representations (`all-MiniLM-L6-v2`, 384 dimensions) that map text into a semantic vector space so semantically similar queries and FAQs sit close together even when wording differs.
- **Cosine Similarity:** Measures directional similarity between normalized vectors in Qdrant (`Distance.COSINE`), ranking entries by semantic closeness rather than raw text overlap.
- **Top-k Retrieval & Hit Rate@3:** Retrieves the top 3 matching FAQs (`TOP_K = 3`) for each query. **Hit Rate@3** is the proportion of test queries where at least one expected FAQ ID appears within the top 3 returned results:
  $$\text{Hit Rate@3} = \frac{\text{Queries with an expected ID in Top-3}}{\text{Total test queries}}$$

## Project Structure

- `faqs.json` — 50 FAQ entries (`id` 1–50, `category`, `question`, `answer`) across 5 support categories (`Billing`, `Account & Auth`, `Shipping & Orders`, `Product Features`, `Troubleshooting`).
- `embed.py` — Loads `faqs.json`, generates normalized embeddings using `sentence-transformers` (`all-MiniLM-L6-v2`), and stores points in a local Qdrant collection (`faq_collection` in `./qdrant_storage`).
- `search.py` — Encodes 10 predefined test queries, performs top-3 cosine similarity search in Qdrant, prints per-query results and scores, and computes **Hit Rate@3**.
- `.gitignore` — Excludes virtual environments, caches, and local `./qdrant_storage` files from version control.

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install sentence-transformers qdrant-client