
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Initialize Gemini client
client = genai.Client()

try:
    print("\nConnecting to Gemini...")

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Explain the purpose of a constitution in 3 simple sentences."
    )

    print("\nGEMINI RESPONSE")
    print("=" * 50)
    print(response.text)
    print("=" * 50)

    print("\nSUCCESS: Gemini API is working!")

except Exception as error:
    print("\nGEMINI API ERROR:")
    print(type(error).__name__)
    print(error)

finally:
    client.close()
