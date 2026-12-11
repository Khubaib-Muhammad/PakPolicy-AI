
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"


# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_documents():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("No extracted documents found!")

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        length_function=len
    )

    all_chunks = []

    for document in documents:

        text = document["content"]

        if not text.strip():
            continue

        # Split the current page
        split_texts = splitter.split_text(text)

        for index, chunk_text in enumerate(split_texts):

            chunk = {
                "chunk_id": (
                    f"{document['document_name']}"
                    f"_page_{document['page_number']}"
                    f"_chunk_{index + 1}"
                ),

                "document_name": document["document_name"],

                "page_number": document["page_number"],

                "chunk_index": index + 1,

                "content": chunk_text,

                "character_count": len(chunk_text)
            }

            all_chunks.append(chunk)

    return all_chunks


def save_chunks(chunks):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )


def main():

    print("=" * 55)
    print("PAKPOLICY AI - TEXT CHUNKING")
    print("=" * 55)

    documents = load_documents()

    print(f"\nExtracted pages loaded: {len(documents)}")

    chunks = create_chunks(documents)

    save_chunks(chunks)

    print(f"\nTotal chunks generated: {len(chunks)}")

    if chunks:
        average_size = sum(
            chunk["character_count"] for chunk in chunks
        ) / len(chunks)

        print(f"Average chunk size: {average_size:.2f} characters")

        print("\nFirst chunk preview:")
        print("-" * 55)

        print("Document:", chunks[0]["document_name"])
        print("Page:", chunks[0]["page_number"])
        print("Content:", chunks[0]["content"][:300])

    print("\nOutput saved to:", OUTPUT_FILE)

    print("\nTEXT CHUNKING COMPLETED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
