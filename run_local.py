"""Run the agent locally without Gradio.

    python run_local.py              # answer all questions (skips cached ones)
    python run_local.py 3 11 18      # only these question indexes (re-answers them)
    python run_local.py --submit YOUR_HF_USERNAME   # submit cached answers

Needs MISTRAL_API_KEY (and ideally TAVILY_API_KEY) in the environment or a .env file.
"""
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.api import download_file, get_questions, submit

CACHE_FILE = "answers_cache.json"
SPACE = "https://huggingface.co/spaces/vaibhav0603/agents_course_final_assignment/tree/main"


def main():
    cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}
    questions = get_questions()

    if len(sys.argv) == 3 and sys.argv[1] == "--submit":
        answers = [{"task_id": k, "submitted_answer": v} for k, v in cache.items()]
        print(json.dumps(submit(sys.argv[2], SPACE, answers), indent=2))
        return

    from src.agent import BasicAgent
    agent = BasicAgent()
    only = {int(a) for a in sys.argv[1:]}
    for i, q in enumerate(questions):
        tid = q["task_id"]
        if only and i not in only:
            continue
        if not only and tid in cache and cache[tid] != "I am unable to answer":
            continue
        path = download_file(tid, q.get("file_name", ""))
        print(f"\n[{i}] {q['question'][:300]}\nfile: {path}")
        cache[tid] = agent(q["question"], file_path=path)
        print(f"[{i}] ANSWER: {cache[tid]}")
        json.dump(cache, open(CACHE_FILE, "w"), indent=2, ensure_ascii=False)

    print("\nSummary:")
    for i, q in enumerate(questions):
        print(f"[{i:2}] {cache.get(q['task_id'], '-')}")


if __name__ == "__main__":
    main()
