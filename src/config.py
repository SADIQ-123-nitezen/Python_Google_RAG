import os
from google import genai

# Validate API key
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY environment variable is missing."
    )

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)

# Model configuration
EMBEDDING_MODEL = "gemini-embedding-2"
GENERATION_MODEL = "gemini-3.8-flash"

# Embedding dimensions
OUTPUT_DIMENSIONALITY = 768