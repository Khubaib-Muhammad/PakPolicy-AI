
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

OUTPUT_DIR = BASE_DIR / "vectorstore"

EMBEDDINGS_FILE = OUTPUT_DIR / "embeddings.npy"


# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found!")

    return chunks


def generate_embeddings(chunks):

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully!")

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    print(f"\nGenerating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def save_embeddings(embeddings):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_FILE,
        embeddings
    )

    print(f"\nEmbeddings saved to: {EMBEDDINGS_FILE}")


def main():

    print("=" * 55)
    print("PAKPOLICY AI - EMBEDDING GENERATION")
    print("=" * 55)

    chunks = load_chunks()

    print(f"\nTotal chunks loaded: {len(chunks)}")

    embeddings = generate_embeddings(chunks)

    save_embeddings(embeddings)

    print("\n" + "=" * 55)
    print("EMBEDDING GENERATION COMPLETED")
    print("=" * 55)

    print(f"Number of vectors: {embeddings.shape[0]}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Embedding shape: {embeddings.shape}")

    print("=" * 55)


if __name__ == "__main__":
    main()
