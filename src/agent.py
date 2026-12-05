import os
import random
import time

from smolagents import CodeAgent, LiteLLMModel, VisitWebpageTool

from src.settings import Settings, TASK_INSTRUCTIONS, api_key_for
from tools.FinalAnswerTool import FinalAnswerTool, clean_answer
from tools.MediaTools import DescribeImageTool, TranscribeAudioTool, YouTubeTranscriptTool
from tools.PythonRunnerTool import PythonRunnerTool
from tools.ReadExcelTool import ReadExcelTool
from tools.ReadTextTool import ReadTextTool
from tools.WikipediaTool import WikiContentFetcher, WikiTitleFinder

settings = Settings()

# Modules the CodeAgent's own Python sandbox may import.
AUTHORIZED_IMPORTS = [
    "pandas", "numpy", "openpyxl", "json", "csv", "re", "math", "statistics",
    "datetime", "collections", "itertools", "unicodedata", "fractions", "decimal",
]


def _optional_tools() -> list:
    """Tools that need extra API keys; skipped (with a warning) if the key is missing."""
    tools = []
    try:
        from tools.WebSearchTool import TavilySearchTool
        tools.append(TavilySearchTool())
    except Exception as e:
        print(f"Tavily search disabled: {e}. Falling back to DuckDuckGo.")
        from smolagents import DuckDuckGoSearchTool
        tools.append(DuckDuckGoSearchTool())
    return tools


class BasicAgent:
    def __init__(self):
        print(f"Using model: {settings.llm_model_id}")
        self.model = LiteLLMModel(model_id=settings.llm_model_id, api_key=api_key_for(settings.llm_model_id))
        self.agent = CodeAgent(
            model=self.model,
            tools=[
                *_optional_tools(),
                VisitWebpageTool(),
                WikiTitleFinder(),
                WikiContentFetcher(),
                YouTubeTranscriptTool(),
                TranscribeAudioTool(),
                DescribeImageTool(),
                ReadExcelTool(),
                ReadTextTool(),
                PythonRunnerTool(),
                FinalAnswerTool(),
            ],
            additional_authorized_imports=AUTHORIZED_IMPORTS,
            max_steps=settings.max_steps,
            planning_interval=4,
        )
        self.max_retries = 4
        self.base_delay = 10

    @staticmethod
    def _build_task(question: str, file_path: str | None) -> str:
        task = f"{TASK_INSTRUCTIONS}\nQuestion:\n{question}\n"
        if file_path:
            ext = os.path.splitext(file_path)[1].lower()
            hint = {
                ".mp3": "Use transcribe_audio on it.",
                ".wav": "Use transcribe_audio on it.",
                ".png": "Use describe_image on it, asking exactly what you need to know.",
                ".jpg": "Use describe_image on it, asking exactly what you need to know.",
                ".xlsx": "Use read_excel or pandas on it.",
                ".csv": "Use pandas on it.",
                ".py": "Use run_python_file to get its real output; read it with read_text if needed.",
            }.get(ext, "Use read_text on it.")
            task += f"\nThe question has an attached file at: {file_path}\n{hint}\n"
        return task

    def __call__(self, question: str, file_path: str | None = None) -> str:
        task = self._build_task(question, file_path)
        for attempt in range(self.max_retries + 1):
            try:
                answer = str(self.agent.run(task))
                # When the step limit is hit, smolagents may return the provider's error text as the "answer".
                if "Error in generating" in answer or "Exception" in answer:
                    raise RuntimeError(answer)
                return clean_answer(answer) or "I am unable to answer"
            except Exception as e:
                msg = str(e).lower()
                transient = ("rate limit", "429", "overload", "503", "high demand", "unavailable", "resource_exhausted")
                if any(t in msg for t in transient) and attempt < self.max_retries:
                    delay = self.base_delay * (2 ** attempt) + random.random()
                    print(f"Rate limited, retrying in {delay:.0f}s ({e})")
                    time.sleep(delay)
                    continue
                print(f"Agent error: {e}")
                return "I am unable to answer"
        return "I am unable to answer"
