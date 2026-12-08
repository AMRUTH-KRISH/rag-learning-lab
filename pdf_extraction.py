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
