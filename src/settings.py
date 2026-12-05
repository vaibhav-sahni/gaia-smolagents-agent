import os
from pydantic import BaseModel, Field


# gemini-2.5-flash is closed to new accounts; Google's error message points to this one.
# Override with a GEMINI_MODEL secret if Google renames it again.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _default_model() -> str:
    """LLM_MODEL_ID wins; otherwise use Gemini if only a Gemini key is set, else Mistral."""
    if os.getenv("LLM_MODEL_ID"):
        return os.environ["LLM_MODEL_ID"]
    if os.getenv("GEMINI_API_KEY") and not os.getenv("MISTRAL_API_KEY"):
        return f"gemini/{GEMINI_MODEL}"
    return "mistral/mistral-medium-latest"


def api_key_for(model_id: str) -> str | None:
    """Pass the Mistral key explicitly; other providers (gemini/, openai/...) read their own env var."""
    if model_id.startswith("mistral/"):
        return os.getenv("MISTRAL_API_KEY")
    return None


class Settings(BaseModel):
    # Main reasoning model: any LiteLLM model id, e.g. "gemini/gemini-2.5-flash".
    llm_model_id: str = Field(default_factory=_default_model)
    # Model used by the image tool; must accept image input. Defaults to the main model.
    vision_model_id: str = Field(default_factory=lambda: os.getenv("VISION_MODEL_ID") or _default_model())
    # Mistral speech-to-text model used by the audio tool when a Mistral key is set.
    transcription_model_id: str = Field(default=os.getenv("TRANSCRIPTION_MODEL_ID", "voxtral-mini-latest"))
    max_steps: int = 12


# GAIA-style instructions, adapted for exact-match scoring (no "FINAL ANSWER:" prefix).
TASK_INSTRUCTIONS = """You are a general AI assistant solving a question from the GAIA benchmark.
Work step by step: search the web, open the most relevant pages with visit_webpage (search snippets are
often incomplete), read attached files, and use Python for any counting or arithmetic.
Verify facts against a primary source (e.g. the actual Wikipedia page) before answering.

When done, call final_answer with ONLY the answer, nothing else. The answer is scored by exact match, so:
- A number: digits only, no thousands separators, no units or $ / % signs unless the question asks for them.
  Apply any rounding or decimal places the question asks for.
- A string: as few words as possible, no articles, no abbreviations (write "Saint Petersburg", not "St. Petersburg"),
  digits written as words only if the question implies it.
- A list: comma + single space separated ("a, b, c"), each element following the rules above.
  Respect any ordering the question asks for (e.g. alphabetical).
- Follow any explicit format in the question exactly (e.g. "first name only", "IOC country code", "algebraic notation").
- Never answer with a sentence or an explanation.
"""
