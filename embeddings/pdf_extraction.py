from pathlib import Path
from pypdf import PdfReader


# ==========================================
# STEP 1: Define PDF location
# ==========================================

PDF_PATH = (
    Path(__file__).resolve().parent
    / "sample_pdfs"
    / "CNN.pdf"
)


# ==========================================
# STEP 2: Open PDF
# ==========================================

reader = PdfReader(str(PDF_PATH))


# ==========================================
# STEP 3: Display PDF Information
# ==========================================

print("\n========== PDF INFORMATION ==========\n")

print("File Name:", PDF_PATH.name)

print("Total Pages:", len(reader.pages))


# ==========================================
# STEP 4: Extract Text Page by Page
# ==========================================

print("\n========== EXTRACTED TEXT ==========\n")

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    print(f"\nPAGE {page_number}")

    print("------------------------------------")

    print(text)

    print("------------------------------------")
