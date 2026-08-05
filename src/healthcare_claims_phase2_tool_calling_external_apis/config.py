from pathlib import Path
from dotenv import load_dotenv
import os

def load_config() -> dict:
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    return {
        "groq_api_key": os.getenv("GROQ_API_KEY"),
        "google_api_key": os.getenv("GOOGLE_API_KEY"),
        #"model": "groq"  # or fallback logic
        "model": "google"
    }