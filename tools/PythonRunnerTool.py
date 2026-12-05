import subprocess
import sys

from smolagents import Tool


class PythonRunnerTool(Tool):
    name = "run_python_file"
    description = "Run a local .py file and return what it prints (stdout, then any stderr)."
    inputs = {"file_path": {"type": "string", "description": "Path to the Python file to run."}}
    output_type = "string"

    def forward(self, file_path: str) -> str:
        try:
            result = subprocess.run(
                [sys.executable, file_path], capture_output=True, text=True, timeout=60
            )
            out = result.stdout
            if result.stderr:
                out += f"\n[stderr]\n{result.stderr}"
            return out or "(no output)"
        except subprocess.TimeoutExpired:
            return "Execution timed out after 60s."
        except Exception as e:
            return f"Execution failed: {e}"
