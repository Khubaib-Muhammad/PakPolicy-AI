
import fitz
import json
from pathlib import Path
from datetime import datetime


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "documents.json"


def extract_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    documents = []

    try:
        pdf = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            # Skip empty pages
            if not text:
                continue

            page_data = {
                "document_name": pdf_path.name,
                "page_number": page_number,
                "content": text
            }

            documents.append(page_data)

        total_pages = len(pdf)
        pdf.close()

        print(f"Total pages: {total_pages}")
        print(f"Extracted pages: {len(documents)}")

        return documents

    except Exception as error:

        print(f"Error processing {pdf_path.name}: {error}")

        return []


def load_all_documents():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return

    all_documents = []

    print("=" * 50)
    print("PAKPOLICY AI - DOCUMENT LOADER")
    print("=" * 50)

    for pdf_path in pdf_files:

        extracted_data = extract_pdf(pdf_path)

        all_documents.extend(extracted_data)

    # Save extracted content
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_documents,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Summary
    print("\n" + "=" * 50)
    print("DOCUMENT EXTRACTION COMPLETED")
    print("=" * 50)

    print(f"PDF files found: {len(pdf_files)}")
    print(f"Pages extracted: {len(all_documents)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("=" * 50)


if __name__ == "__main__":

    load_all_documents()
