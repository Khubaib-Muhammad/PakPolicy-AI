
import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_DIR = BASE_DIR / "vectorstore"

INDEX_FILE = VECTOR_DIR / "policy_index.faiss"

METADATA_FILE = VECTOR_DIR / "metadata.json"


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


class PolicyRetriever:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(INDEX_FILE)
        )

        with open(METADATA_FILE, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS index and metadata count mismatch!"
            )

        print("Retriever initialized successfully!")

    def search(self, query, top_k=TOP_K):

        if not query.strip():
            return []

        # Convert user question into an embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = query_embedding.astype(
            np.float32
        )

        # Search FAISS
        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            chunk = self.metadata[idx]

            result = {
                "document_name": chunk["document_name"],
                "page_number": chunk["page_number"],
                "content": chunk["content"],
                "similarity_score": float(score)
            }

            results.append(result)

        return results


def main():

    print("\n" + "=" * 60)
    print("PAKPOLICY AI - SEMANTIC RETRIEVAL ENGINE")
    print("=" * 60)

    retriever = PolicyRetriever()

    print("\nAsk a question about Pakistani policies.")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() == "exit":
            print("\nClosing retriever...")
            break

        if not query:
            print("Please enter a question.")
            continue

        results = retriever.search(query)

        print("\n" + "=" * 60)
        print("RETRIEVED DOCUMENTS")
        print("=" * 60)

        for i, result in enumerate(results, start=1):

            print(f"\nRESULT {i}")
            print("-" * 60)

            print("Document:", result["document_name"])

            print("Page:", result["page_number"])

            print(
                "Similarity:",
                round(result["similarity_score"], 4)
            )

            print("\nContent:")
            print(result["content"])

        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
