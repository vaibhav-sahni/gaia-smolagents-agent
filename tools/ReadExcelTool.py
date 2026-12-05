import pandas as pd
from smolagents.tools import Tool


class ReadExcelTool(Tool):
    name = "read_excel"
    description = "Read every sheet of an .xlsx file and return each as CSV text with its column names."
    inputs = {"file_path": {"type": "string", "description": "Path of the .xlsx file."}}
    output_type = "string"

    def forward(self, file_path: str) -> str:
        try:
            sheets = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
            parts = [f"## Sheet: {name}\n{df.to_csv(index=False)}" for name, df in sheets.items()]
            return "\n".join(parts)
        except Exception as e:
            return f"Error reading Excel file {file_path}: {e}"
