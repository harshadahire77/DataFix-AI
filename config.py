import os

from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env", override=True)


# ==========================================
# Available Model Configuration
# ==========================================

def get_model_candidates():

    primary = os.getenv(
        "GEMINI_MODEL", ""
    ).strip()

    fallbacks = os.getenv(
        "GEMINI_FALLBACK_MODELS", ""
    )

    candidates = [primary]

    candidates.extend(
        model.strip()
        for model in fallbacks.split(",")
    )

    models = []

    for model in candidates:

        model = model.removeprefix("models/")

        if model and model not in models:

            models.append(model)

    if not models:

        raise ValueError(
            "No Gemini models configured"
        )

    # Maximum three models per planning attempt

    return models[:3]


# ==========================================
# Offline Fallback Configuration
# ==========================================

def allow_offline_fallback():

    return os.getenv(
        "DATAFIX_ALLOW_OFFLINE_FALLBACK",
        "false"
    ).strip().lower() in [
        "true", "yes", "1"
    ]


# ==========================================
# Create Gemini LLM
# ==========================================

def get_llm(model_name=None):

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:

        raise ValueError(
            "Google API key is missing"
        )

    if model_name is None:

        model_name = get_model_candidates()[0]

    timeout = int(
        os.getenv("GEMINI_TIMEOUT", "25")
    )

    if timeout <= 0:

        raise ValueError(
            "GEMINI_TIMEOUT must be positive"
        )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
        timeout=timeout,
        max_retries=1,
        max_output_tokens=4096
    )