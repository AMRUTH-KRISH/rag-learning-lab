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
    "gemini-3.8-flash"
)


# ==========================================
# STEP 2: VALIDATE API KEY
# ==========================================

if not API_KEY:

    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )


# ==========================================
# STEP 3: INITIALIZE GEMINI CLIENT
# ==========================================

client = genai.Client(
    api_key=API_KEY
)

print("Gemini client initialized successfully!")


# ==========================================
# STEP 4: GENERATE RESPONSE
# ==========================================

def generate_response(
    experiment_name,
    prompt,
    system_instruction=None,
    temperature=0.3,
    max_output_tokens=400
):

    print("\n======================================")

    print("EXPERIMENT:", experiment_name)

    print("======================================")

    try:

        # Prepare API request

        request_arguments = {

            "model": MODEL_NAME,

            "input": prompt,

            "generation_config": {

                "temperature": temperature,

                "max_output_tokens": max_output_tokens

            }

        }

        # Add system instruction if provided

        if system_instruction:

            request_arguments["system_instruction"] = (
                system_instruction
            )

        # Send request to Gemini

        response = client.interactions.create(
            **request_arguments
        )

        # Extract generated response

        answer = response.output_text

        if not answer:

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        print("\nGENERATED RESPONSE:\n")

        print(answer)

    except Exception as error:

        print("\nAPI request failed:")

        print(error)


# ==========================================
# EXPERIMENT 1: SIMPLE PROMPT
# ==========================================

prompt_1 = """
Explain Convolutional Neural Networks.
"""

generate_response(

    experiment_name="Simple Prompt",

    prompt=prompt_1,

    temperature=0.3

)


# ==========================================
# EXPERIMENT 2: STRUCTURED PROMPT
# ==========================================

prompt_2 = """
Explain Convolutional Neural Networks.

Target audience: Beginners.

Cover the following:

1. Definition of CNN.
2. Main components.
3. How CNN works.
4. Applications.

Use simple language and practical examples.

Organize the answer using headings.
"""

generate_response(

    experiment_name="Structured Prompt",

    prompt=prompt_2,

    temperature=0.3

)


# ==========================================
# EXPERIMENT 3: SYSTEM INSTRUCTION
# ==========================================

system_instruction = """
You are an experienced Deep Learning tutor.

Your target audience is beginners.

Follow these rules:

1. Explain concepts in simple language.
2. Use practical examples.
3. Avoid unnecessary technical jargon.
4. Organize answers using headings.
5. Do not invent technical facts.
"""

prompt_3 = """
Explain Convolutional Neural Networks.
"""

generate_response(

    experiment_name="System Instruction",

    prompt=prompt_3,

    system_instruction=system_instruction,

    temperature=0.3

)


# ==========================================
# EXPERIMENT 4: TEMPERATURE COMPARISON
# ==========================================

temperature_prompt = """
Explain the concept of Machine Learning
using a simple real-world example.
"""


generate_response(

    experiment_name="Low Temperature",

    prompt=temperature_prompt,

    temperature=0.1

)


generate_response(

    experiment_name="Higher Temperature",

    prompt=temperature_prompt,

    temperature=0.8

)


print("\nAll prompt experiments completed!")