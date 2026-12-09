import re

def clean_text(text):

    # Step 1: Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
