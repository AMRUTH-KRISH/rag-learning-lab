import os

from dotenv import load_dotenv
from google import genai


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# ==========================================
# STEP 2: VALIDATE API KEY
# ==========================================

if not API_KEY:

    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Check your .env file."
    )


# ==========================================
# STEP 3: INITIALIZE GEMINI CLIENT
# ==========================================

client = genai.Client(
    api_key=API_KEY
)

print("Gemini client initialized successfully!")


# ==========================================
# STEP 4: PREPARE USER PROMPT
# ==========================================

user_prompt = """
Explain Convolutional Neural Networks.

Cover the following:
1. What is a CNN?
2. What are its main components?
3. What are its common applications?

Explain in simple language with an example.
"""


# ==========================================
# STEP 5: SEND REQUEST TO GEMINI
# ==========================================

try:

    print("\nSending request to Gemini...\n")

    response = client.interactions.create(

    model=MODEL_NAME,

    system_instruction=(
        "You are a technical tutor. "
        "Explain concepts in simple language "
        "with practical examples."
    ),

    input=user_prompt

)


    # ==========================================
    # STEP 6: RECEIVE AND DISPLAY RESPONSE
    # ==========================================

    answer = response.output_text

    if not answer:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    print("========== GEMINI RESPONSE ==========\n")

    print(answer)

    print("\n=====================================")

    print("\nLLM API call completed successfully!")


except Exception as error:

    print("\nGemini API request failed.")

    print("Error:", error)
