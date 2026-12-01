import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("faqs.json")
QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "faq_collection"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_faqs(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        faqs = json.load(f)
    if len(faqs) != 50:
        raise ValueError(f"Expected 50 FAQs in {path}, found {len(faqs)}")
    return faqs


def main() -> None:
    faqs = load_faqs(DATA_PATH)
    model = SentenceTransformer(MODEL_NAME)

    texts = [f"{item['question']} {item['answer']}" for item in faqs]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    vector_size = embeddings.shape[1]
    client = QdrantClient(path=QDRANT_PATH)

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=int(faq["id"]),
            vector=vector.tolist(),
            payload={
                "faq_id": int(faq["id"]),
                "category": faq.get("category", ""),
                "question": faq["question"],
                "answer": faq["answer"],
            },
        )
        for faq, vector in zip(faqs, embeddings)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Successfully embedded and stored {len(points)} FAQs in '{COLLECTION_NAME}' ({vector_size}d).")


if __name__ == "__main__":
    main()