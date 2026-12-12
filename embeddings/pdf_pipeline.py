from pathlib import Path
from pypdf import PdfReader
import re


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = (
    BASE_DIR
    / "sample_pdfs"
    / "CNN.pdf"
)

CHUNK_SIZE = 500

CHUNK_OVERLAP = 75


# ==========================================
# STEP 1: PDF EXTRACTION
# ==========================================

def extract_pdf_pages(pdf_path):

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError(
            "The PDF is encrypted. Provide an accessible PDF."
        )

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        raw_text = page.extract_text() or ""

        extracted_pages.append({

            "source": pdf_path.name,

            "page_number": page_number,

            "raw_text": raw_text

        })

    return extracted_pages


# ==========================================
# STEP 2: TEXT CLEANING
# ==========================================

def clean_text(text):

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove soft hyphen characters
    text = text.replace("\u00ad", "")

    # Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


# ==========================================
# STEP 3: TEXT CHUNKING
# ==========================================

def split_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Avoid cutting words unnecessarily
        if end < len(text):

            split_at = text.rfind(" ", start, end)

            if split_at > start:
                end = split_at

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


# ==========================================
# STEP 4: COMPLETE DOCUMENT PROCESSING
# ==========================================

def process_pdf(pdf_path):

    # Extract text from PDF
    pages = extract_pdf_pages(pdf_path)

    processed_chunks = []

    for page in pages:

        # Clean extracted text
        cleaned_text = clean_text(
            page["raw_text"]
        )

        if not cleaned_text:
            print(
                f"Warning: No text extracted from page "
                f"{page['page_number']}"
            )
            continue

        # Divide page text into chunks
        chunks = split_into_chunks(cleaned_text)

        # Attach metadata
        for chunk_index, chunk in enumerate(chunks, start=1):

            processed_chunks.append({

                "id": (
                    f"{pdf_path.stem}"
                    f"-p{page['page_number']}"
                    f"-c{chunk_index}"
                ),

                "text": chunk,

                "metadata": {

                    "source": page["source"],

                    "page_number": page["page_number"],

                    "chunk_index": chunk_index

                }

            })

    return pages, processed_chunks


# ==========================================
# STEP 5: RUN THE PIPELINE
# ==========================================

if __name__ == "__main__":

    print("\nStarting PDF Processing...\n")

    pages, chunks = process_pdf(PDF_PATH)

    print("PDF Name:", PDF_PATH.name)

    print("Total Pages:", len(pages))

    print("Total Chunks:", len(chunks))

    print("\n========== PROCESSED CHUNKS ==========\n")

    for chunk in chunks[:5]:

        print("Chunk ID:", chunk["id"])

        print("Content:", chunk["text"])

        print("Metadata:", chunk["metadata"])

        print("------------------------------------")

    empty_pages = [
        page for page in pages
        if not page["raw_text"].strip()
    ]

    if empty_pages:

        print(
            "\nWarning:",
            len(empty_pages),
            "page(s) contained no extractable text."
        )

        print(
            "Check whether these pages contain scanned images "
            "or other unsupported content."
        )

    print("\nPDF Processing Completed!")
