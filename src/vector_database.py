
import json
import numpy as np
import faiss

from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

EMBEDDINGS_FILE = BASE_DIR / "vectorstore" / "embeddings.npy"

INDEX_FILE = BASE_DIR / "vectorstore" / "policy_index.faiss"

METADATA_FILE = BASE_DIR / "vectorstore" / "metadata.json"


def load_data():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count mismatch!")

    return chunks, embeddings


def build_index(embeddings):

    print("\nBuilding FAISS index...")

    dimension = embeddings.shape[1]

    # Cosine similarity through normalized vectors
    index = faiss.IndexFlatIP(dimension)

    index.add(
        embeddings.astype(np.float32)
    )

    print("FAISS index created successfully!")

    return index


def save_index(index, chunks):

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    with open(METADATA_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nIndex saved:", INDEX_FILE)
    print("Metadata saved:", METADATA_FILE)


def main():

    print("=" * 55)
    print("PAKPOLICY AI - FAISS VECTOR DATABASE")
    print("=" * 55)

    chunks, embeddings = load_data()

    print("Chunks loaded:", len(chunks))
    print("Embedding dimensions:", embeddings.shape[1])

    index = build_index(embeddings)

    save_index(index, chunks)

    print("\n" + "=" * 55)
    print("VECTOR DATABASE CREATED")
    print("=" * 55)

    print("Total indexed vectors:", index.ntotal)
    print("Vector dimensions:", index.d)

    print("=" * 55)


if __name__ == "__main__":
    main()
