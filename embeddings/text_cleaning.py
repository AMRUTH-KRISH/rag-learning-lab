import re

def clean_text(text):

    # Step 1: Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    
    # Step 2: Remove soft hyphen characters
    text = text.replace("\u00ad", "")

    # Step 3: Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

