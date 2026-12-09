import re

def clean_text(text):

    # Step 1: Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    
    # Step 2: Remove soft hyphen characters
    text = text.replace("\u00ad", "")

    # Step 3: Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Step 4: Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)
    
    # Step 5: Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Step 6: Remove leading and trailing whitespace
    text = text.strip()
    
    return text


# Sample extracted text

raw_text = """
    Amazon     EC2


    provides       scalable
    computing capacity
    in the AWS cloud.


    It allows users to launch
    virtual servers.
"""

# Clean the text

cleaned_text = clean_text(raw_text)


print("========== ORIGINAL TEXT ==========")

print(raw_text)

print("\n========== CLEANED TEXT ==========")

print(cleaned_text)


