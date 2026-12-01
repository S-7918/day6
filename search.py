from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "faq_collection"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3

# 10 test queries and expected FAQ IDs aligned with faqs.json (IDs 1..50)
TEST_CASES: list[dict] = [
    {"query": "I was double charged on my monthly invoice", "expected_ids": [1, 3]},
    {"query": "Locked out after too many login attempts", "expected_ids": [2, 15]},
    {"query": "Can I change my delivery address after checkout?", "expected_ids": [22, 24]},
    {"query": "How do I export my workspace data to CSV?", "expected_ids": [31, 35]},
    {"query": "The app crashes right after opening on mobile", "expected_ids": [41, 44]},
    {"query": "How do I cancel my subscription without penalty?", "expected_ids": [4, 7]},
    {"query": "Where can I download my tax receipt?", "expected_ids": [6, 9]},
    {"query": "Can I invite a teammate with read-only access?", "expected_ids": [32, 37]},
    {"query": "My package tracking hasn't moved in four days", "expected_ids": [23, 27]},
    {"query": "How do I turn off email notifications?", "expected_ids": [33, 39]},
]


def search_top_k(
    query: str,
    model: SentenceTransformer,
    client: QdrantClient,
    k: int = TOP_K,
) -> list[dict]:
    query_vector = model.encode(query, normalize_embeddings=True).tolist()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
    )
    return [
        {
            "id": point.payload["faq_id"],
            "score": round(float(point.score), 4),
            "question": point.payload["question"],
        }
        for point in response.points
    ]


def evaluate(model: SentenceTransformer, client: QdrantClient) -> float:
    hits = 0
    print(f"\nRunning evaluation on {len(TEST_CASES)} queries (Top-{TOP_K})...\n")

    for idx, case in enumerate(TEST_CASES, start=1):
        results = search_top_k(case["query"], model, client, k=TOP_K)
        retrieved_ids = [r["id"] for r in results]
        expected_set = set(case["expected_ids"])
        is_hit = any(rid in expected_set for rid in retrieved_ids)
        if is_hit:
            hits += 1

        status = "HIT " if is_hit else "MISS"
        print(f"[{status}] Q{idx:02d}: \"{case['query']}\"")
        print(f"       Expected IDs: {case['expected_ids']} | Retrieved Top-{TOP_K}: {retrieved_ids}")
        for rank, r in enumerate(results, start=1):
            print(f"         {rank}. (ID {r['id']}, score={r['score']}) {r['question']}")

    hit_rate = hits / len(TEST_CASES)
    print("-" * 72)
    print(f"Final Hit Rate@{TOP_K}: {hits}/{len(TEST_CASES)} = {hit_rate:.2f} ({hit_rate * 100:.1f}%)")
    return hit_rate


def main() -> None:
    model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(path=QDRANT_PATH)
    evaluate(model, client)


if __name__ == "__main__":
    main()