"""Small client for the course scoring API (questions, files, submit)."""
import os
import tempfile

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"
FILES_DIR = os.path.join(tempfile.gettempdir(), "gaia_files")


def get_questions() -> list[dict]:
    resp = requests.get(f"{API_URL}/questions", timeout=30)
    resp.raise_for_status()
    return resp.json()


def download_file(task_id: str, file_name: str) -> str | None:
    """Download the attachment for a task and return its local path (or None)."""
    if not file_name:
        return None
    os.makedirs(FILES_DIR, exist_ok=True)
    path = os.path.join(FILES_DIR, file_name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    resp = requests.get(f"{API_URL}/files/{task_id}", timeout=60)
    if resp.status_code == 200:
        with open(path, "wb") as f:
            f.write(resp.content)
        return path

    # The course API often returns 404 for attachments; fall back to the GAIA dataset itself.
    # Needs an HF_TOKEN secret from an account that accepted the GAIA dataset terms.
    print(f"Course API has no file for {task_id} (HTTP {resp.status_code}); trying the GAIA dataset.")
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id="gaia-benchmark/GAIA",
            repo_type="dataset",
            filename=f"2023/validation/{file_name}",
            token=os.getenv("HF_TOKEN"),
        )
    except Exception as e:
        print(f"Could not download {file_name} from GAIA either: {e}")
        return None


def submit(username: str, agent_code: str, answers: list[dict]) -> dict:
    payload = {"username": username.strip(), "agent_code": agent_code, "answers": answers}
    resp = requests.post(f"{API_URL}/submit", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()
