import re

from smolagents.tools import Tool


def clean_answer(answer: str) -> str:
    """Light, format-preserving cleanup for exact-match scoring.

    Only removes wrapping the model tends to add (FINAL ANSWER prefix, markdown,
    LaTeX \\boxed{}, quotes, a trailing period). Never strips characters that can
    be part of a real answer such as apostrophes, accents, '#', '+' or '='.
    """
    a = str(answer).strip()
    a = re.sub(r"^\s*final\s*answer\s*[:\-]?\s*", "", a, flags=re.I)
    boxed = re.search(r"\\boxed\{([^}]*)\}", a)
    if boxed:
        a = boxed.group(1)
    a = a.replace("**", "").replace("`", "").strip()
    a = a.strip("$").strip()
    if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'":
        a = a[1:-1].strip()
    # Drop a trailing period unless it ends a number like "3." (rare) or an abbreviation-only answer.
    if a.endswith(".") and not re.search(r"\d\.$", a):
        a = a[:-1].rstrip()
    a = re.sub(r"\s+", " ", a)
    a = re.sub(r"\s*,\s*", ", ", a) if "," in a and not re.fullmatch(r"[\d,\.]+", a) else a
    return a


class FinalAnswerTool(Tool):
    name = "final_answer"
    description = (
        "Submit the final answer. Pass ONLY the answer itself (a number, a few words, or a "
        "comma-separated list) with no explanation, no units unless asked, no markdown."
    )
    inputs = {"answer": {"type": "any", "description": "The final answer, nothing else."}}
    output_type = "any"

    def forward(self, answer):
        cleaned = clean_answer(answer)
        return cleaned or "I am unable to answer"
