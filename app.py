import json
import os

import gradio as gr
import pandas as pd

from src.agent import BasicAgent
from src.api import download_file, get_questions, submit

CACHE_FILE = "answers_cache.json"

# This Space runs on ZeroGPU hardware, which refuses to start unless at least one
# @spaces.GPU function exists. The agent only calls APIs, so this is a no-op placeholder.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def answer_all(rerun_failed: bool = True, progress=gr.Progress()):
    """Run the agent on every question, caching answers so a crash or restart doesn't lose work."""
    agent = BasicAgent()
    cache = load_cache()
    questions = get_questions()
    for q in progress.tqdm(questions, desc="Answering"):
        tid = q["task_id"]
        prev = cache.get(tid)
        if prev and not (rerun_failed and prev == "I am unable to answer"):
            continue
        path = download_file(tid, q.get("file_name", ""))
        print(f"\n=== {tid} ===\n{q['question']}\nfile: {path}")
        cache[tid] = agent(q["question"], file_path=path)
        print(f"-> {cache[tid]}")
        save_cache(cache)
    return results_table(questions, cache)


def results_table(questions, cache) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Task ID": q["task_id"], "Question": q["question"][:200], "Answer": cache.get(q["task_id"], "")}
         for q in questions]
    )


def run_answers(progress=gr.Progress()):
    df = answer_all(progress=progress)
    return f"Answered {int((df['Answer'] != '').sum())}/{len(df)} questions. Review, then submit.", df


def submit_cached(profile: gr.OAuthProfile | None):
    if not profile:
        return "Please log in to Hugging Face first.", None
    cache = load_cache()
    if not cache:
        return "No cached answers yet. Run the agent first.", None
    space_id = os.getenv("SPACE_ID", "vaibhav0603/agents_course_final_assignment")
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    answers = [{"task_id": k, "submitted_answer": v} for k, v in cache.items()]
    try:
        r = submit(profile.username, agent_code, answers)
    except Exception as e:
        return f"Submission failed: {e}", None
    status = (
        f"Submission successful!\nUser: {r.get('username')}\n"
        f"Score: {r.get('score', 'N/A')}% ({r.get('correct_count', '?')}/{r.get('total_attempted', '?')} correct)\n"
        f"{r.get('message', '')}"
    )
    return status, results_table(get_questions(), cache)


def clear_cache():
    if os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)
    return "Cache cleared.", None


with gr.Blocks() as demo:
    gr.Markdown("# GAIA Agent: Final Assignment")
    gr.Markdown(
        "1. Log in. 2. **Run agent** (answers are cached, so you can re-run to retry failed questions). "
        "3. **Submit cached answers**."
    )
    gr.LoginButton()
    with gr.Row():
        run_btn = gr.Button("Run agent on all questions", variant="primary")
        submit_btn = gr.Button("Submit cached answers")
        clear_btn = gr.Button("Clear cache")
    status = gr.Textbox(label="Status", lines=5, interactive=False)
    table = gr.DataFrame(label="Answers", wrap=True)

    run_btn.click(run_answers, outputs=[status, table])
    submit_btn.click(submit_cached, outputs=[status, table])
    clear_btn.click(clear_cache, outputs=[status, table])

if __name__ == "__main__":
    demo.launch(debug=True, share=False)
