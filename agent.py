"""
CSV / Data Q&A Agent
---------------------
Takes a CSV file + a plain-English question, asks an LLM (Groq) to write a
short pandas snippet that answers it, executes that snippet in a restricted
sandbox, and returns the *actually computed* result — never a guessed number.

Usage:
    python agent.py --csv sample_data/sales_data.csv                 # interactive mode
    python agent.py --csv sample_data/sales_data.csv --batch sample_qa/questions.txt --out sample_qa/answers.json
"""

import argparse
import json
import os
import re
import sys
import traceback

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads a .env file in the current directory, if present
except ImportError:
    pass  # dotenv is optional - falls back to a real system env var

try:
    from groq import Groq
except ImportError:
    Groq = None


MODEL_NAME = "llama-3.3-70b-versatile"  # good balance of speed + reasoning for code-gen

SYSTEM_PROMPT_TEMPLATE = """You are a data analyst assistant. You will be given:
1. The schema of a pandas DataFrame called `df` (columns, dtypes, and a few sample rows).
2. A plain-English question about the data.

Your job: write a SHORT python snippet using ONLY the variables `df` (already loaded)
and `pd` (pandas, already imported) that computes the answer and stores it in a
variable named `result`.

Rules:
- Do NOT read/write files, import modules, use `open`, `exec`, `eval`, network calls, or access anything outside `df` and `pd`.
- `result` should be the direct answer: a number, string, or a small pandas
  DataFrame/Series (e.g. a groupby table), NOT a full sentence.
- If the question requires multiple steps (grouping, sorting, filtering, %
  growth, etc.), do all of it in the snippet — don't leave partial logic.
- For grouping by month/quarter/year on a date column, do NOT use
  `.dt.to_period(...)` or frequency-alias strings like "M"/"Q"/"Y" (they
  break across pandas versions). Instead build a plain string label, e.g.
  `df[col].dt.strftime('%Y-%m')` for month, or use `df[col].dt.year` and
  `df[col].dt.quarter` as separate integer columns to group by.
- Return ONLY the code, no explanation, no markdown fences, no comments about what you're doing.

DataFrame schema:
{schema}
"""


def build_schema_description(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    lines.append("Columns:")
    for col in df.columns:
        dtype = str(df[col].dtype)
        sample_vals = df[col].dropna().unique()[:5]
        lines.append(f"  - {col} ({dtype}), example values: {list(sample_vals)}")
    lines.append("\nFirst 3 rows:")
    lines.append(df.head(3).to_string())
    return "\n".join(lines)


def extract_code(raw_response: str) -> str:
    """Strip markdown fences if the model added them despite instructions."""
    code = raw_response.strip()
    code = re.sub(r"^```(?:python)?\s*", "", code)
    code = re.sub(r"\s*```$", "", code)
    return code.strip()


# Only these builtins are allowed inside the generated snippet's exec sandbox.
SAFE_BUILTINS = {
    "len": len, "range": range, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "abs": abs, "round": round, "list": list, "dict": dict,
    "str": str, "float": float, "int": int, "bool": bool, "zip": zip,
    "enumerate": enumerate,
}

# Reject snippets that try to escape the sandbox even before we exec them.
FORBIDDEN_PATTERNS = [
    r"\bimport\b", r"\bopen\s*\(", r"\bexec\s*\(", r"\beval\s*\(",
    r"__[a-zA-Z_]+__", r"\bos\.", r"\bsys\.", r"\bsubprocess\b",
    r"\binput\s*\(",
]


def is_code_safe(code: str) -> tuple[bool, str]:
    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, code):
            return False, f"Blocked: generated code matched forbidden pattern `{pattern}`"
    return True, ""


def run_generated_code(code: str, df: pd.DataFrame):
    """Execute the LLM-generated pandas snippet in a restricted namespace."""
    safe, reason = is_code_safe(code)
    if not safe:
        raise RuntimeError(reason)

    local_ns = {"df": df, "pd": pd}
    global_ns = {"__builtins__": SAFE_BUILTINS}
    exec(code, global_ns, local_ns)  # noqa: S102 - sandboxed on purpose, see SAFE_BUILTINS

    if "result" not in local_ns:
        raise RuntimeError("Generated code did not set a `result` variable.")
    return local_ns["result"]


def ask_llm_for_code(client, question: str, schema: str) -> str:
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(schema=schema)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


def answer_question(client, df: pd.DataFrame, schema: str, question: str, stringify_result: bool = True) -> dict:
    """Full pipeline for one question. Returns a dict with code, result, and any error.

    stringify_result=True (default, used by the CLI/batch mode) converts DataFrame/Series
    results to text so they're safe to print or dump to JSON. The Streamlit UI passes
    False so it can render tables/charts from the live pandas object instead.
    """
    record = {"question": question, "code": None, "result": None, "error": None}
    try:
        raw = ask_llm_for_code(client, question, schema)
        code = extract_code(raw)
        record["code"] = code
        result = run_generated_code(code, df)

        if stringify_result and isinstance(result, (pd.DataFrame, pd.Series)):
            record["result"] = result.to_string()
        else:
            record["result"] = result
    except Exception as e:  # noqa: BLE001 - surface any failure to the user, don't crash the batch
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc(limit=2)
    return record


def print_answer(record: dict):
    print(f"\nQ: {record['question']}")
    if record["error"]:
        print(f"  ERROR: {record['error']}")
        return
    print(f"  Generated code:\n    {record['code'].replace(chr(10), chr(10) + '    ')}")
    print(f"  Answer: {record['result']}")


def load_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Best-effort date parsing so growth/trend-over-time questions work out of the box.
    for col in df.columns:
        if "date" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
            except (ValueError, TypeError):
                pass
    return df


def main():
    parser = argparse.ArgumentParser(description="CSV Q&A Agent (pandas code-gen via Groq)")
    parser.add_argument("--csv", required=True, help="Path to the CSV file to load")
    parser.add_argument("--batch", help="Path to a text file, one question per line")
    parser.add_argument("--out", help="Where to save batch results as JSON")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: Set the GROQ_API_KEY environment variable first.")
        print("  export GROQ_API_KEY=your_key_here")
        sys.exit(1)
    if Groq is None:
        print("ERROR: the `groq` package is not installed. Run: pip install groq")
        sys.exit(1)

    client = Groq(api_key=api_key)
    df = load_dataframe(args.csv)
    schema = build_schema_description(df)

    if args.batch:
        with open(args.batch) as f:
            questions = [line.strip() for line in f if line.strip()]
        results = []
        for q in questions:
            record = answer_question(client, df, schema, q)
            print_answer(record)
            results.append(record)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nSaved {len(results)} results to {args.out}")
        return

    print(f"Loaded {args.csv} ({df.shape[0]} rows, {df.shape[1]} cols). Ask questions, or type 'exit'.")
    while True:
        question = input("\n> ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        record = answer_question(client, df, schema, question)
        print_answer(record)


if __name__ == "__main__":
    main()
