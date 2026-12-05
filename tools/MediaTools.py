"""Tools that turn audio, images and YouTube videos into text the agent can reason over."""
import base64
import mimetypes
import os
import re

import requests
from litellm import completion
from smolagents import Tool

from src.settings import GEMINI_MODEL, Settings, api_key_for

settings = Settings()


class TranscribeAudioTool(Tool):
    name = "transcribe_audio"
    description = "Transcribe a local audio file (mp3, wav, m4a) to text."
    inputs = {"file_path": {"type": "string", "description": "Local path of the audio file."}}
    output_type = "string"

    def forward(self, file_path: str) -> str:
        if settings.llm_model_id.startswith("gemini/") or not os.getenv("MISTRAL_API_KEY"):
            return self._gemini(file_path)
        api_key = os.getenv("MISTRAL_API_KEY")
        try:
            with open(file_path, "rb") as f:
                resp = requests.post(
                    "https://api.mistral.ai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": (os.path.basename(file_path), f)},
                    data={"model": settings.transcription_model_id},
                    timeout=180,
                )
            resp.raise_for_status()
            return resp.json().get("text", "") or "Empty transcript."
        except Exception as e:
            return f"Transcription error: {e}"

    @staticmethod
    def _gemini(file_path: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return "Error: set MISTRAL_API_KEY or GEMINI_API_KEY to transcribe audio."
        try:
            mime = mimetypes.guess_type(file_path)[0] or "audio/mpeg"
            with open(file_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={"contents": [{"parts": [
                    {"text": "Transcribe this audio word for word. Output only the transcript."},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]}]},
                timeout=180,
            )
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts) or "Empty transcript."
        except Exception as e:
            return f"Transcription error: {e}"


class DescribeImageTool(Tool):
    name = "describe_image"
    description = (
        "Look at a local image file and answer a question about it. Be specific in the question, "
        "e.g. 'List every piece on the chess board with its square, in FEN if possible'."
    )
    inputs = {
        "file_path": {"type": "string", "description": "Local path of the image."},
        "question": {"type": "string", "description": "What you need to know about the image."},
    }
    output_type = "string"

    def forward(self, file_path: str, question: str) -> str:
        try:
            mime = mimetypes.guess_type(file_path)[0] or "image/png"
            with open(file_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            resp = completion(
                model=settings.vision_model_id,
                api_key=api_key_for(settings.vision_model_id),
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }],
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"Image error: {e}"


class YouTubeTranscriptTool(Tool):
    name = "youtube_transcript"
    description = "Get the spoken transcript (captions) of a YouTube video from its URL."
    inputs = {"url": {"type": "string", "description": "YouTube video URL."}}
    output_type = "string"

    def forward(self, url: str) -> str:
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
        if not m:
            return "Could not find a video id in that URL."
        try:
            from youtube_transcript_api import YouTubeTranscriptApi

            transcript = YouTubeTranscriptApi().fetch(m.group(1))
            return "\n".join(s.text for s in transcript)
        except Exception as e:
            return f"Transcript unavailable: {e}. Try searching the web for the video's content instead."
