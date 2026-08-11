# CSV / Data Q&A Agent

Answers plain-English questions about a CSV file by generating and **executing**
real pandas code — not by guessing numbers from context. Built for the
24-Hour AI Agent Challenge (Junior AI Research Associate, Rooman Technologies).

> "My agent takes a CSV file + a natural-language question and produces a
> computed answer, along with the exact pandas code used to get it."

## How it works

```
User question
      |
      v
Load CSV into a pandas DataFrame, build a schema summary
(columns, dtypes, sample values, first 3 rows)
      |
      v
Send schema + question to an LLM (Groq / Llama 3.3 70B) with a system
prompt that says: "write pandas code, store the answer in `result`"
      |
      v
Strip markdown fences, run a safety check against the generated code
      |
      v
Execute the code in a restricted sandbox (only `df` and `pd` available,
no imports/file/network access)
      |
      v
Return the computed `result` + the code that produced it
```

## Setup

1. Clone this repo and `cd` into it.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Get a free API key at [console.groq.com](https://console.groq.com) and set it:
   ```bash
   export GROQ_API_KEY=your_key_here
   ```

## Running it

**Interactive mode** — ask questions one at a time:
```bash
python agent.py --csv sample_data/sales_data.csv
```
```
> Which region had the highest total revenue?

Generated code:
    result = df.groupby("region")["revenue"].sum().idxmax()
Answer: North
```

**Batch mode** — run a list of questions and save results as JSON:
```bash
python agent.py --csv sample_data/sales_data.csv --batch sample_qa/questions.txt --out sample_qa/answers.json
```

**Interactive web UI** — a full data-analysis-style app:
```bash
streamlit run app.py
```
This opens a browser tab where you can:
- Upload your own CSV **or Excel** file (or use the bundled sample data)
- See a **dataset overview** panel — row/column preview, summary statistics
  (`.describe()`), and a data-quality check (duplicate rows, missing values
  per column)
- Click **dynamically generated suggested questions**, built from your
  dataset's actual column names
- Ask questions in a chat box and get answers rendered as tables plus
  **multicolor Plotly charts** — it auto-picks Bar / Line / Pie based on the
  question wording (e.g. "trend" → line, "breakdown" → pie), and you can
  switch chart type manually per answer
- **Download any result as CSV**
- See the exact pandas code behind every answer, in a collapsible section

## Sample data & results

- `sample_data/sales_data.csv` — 36 orders across 4 regions, 3 categories, Jan–Sep 2024
- `sample_qa/questions.txt` — the 10 questions used for testing
- `sample_qa/questions_and_answers.json` — questions, generated code, and computed answers
  (produced by running the execution pipeline directly against the sample data)

## How answers avoid hallucination

This is the core design constraint of the agent, so it's worth stating explicitly:

- The LLM **never** states a number directly. It only ever writes a pandas
  snippet that computes one.
- That snippet is executed for real against the actual DataFrame — the
  number shown to the user comes from pandas, not from the model's token
  predictions.
- Every answer is returned alongside the exact code that produced it, so a
  reviewer can verify the logic independently of trusting the model.
- A regex-based pre-check blocks generated code containing `import`, `open(`,
  `exec(`, `eval(`, `os.`, `sys.`, `subprocess`, or dunder attributes before
  it's ever executed, and the sandbox's `__builtins__` is replaced with a
  small allow-list (no `__import__`, no file I/O). This limits — though
  doesn't perfectly eliminate — what a malicious or malformed snippet could do.

## Design tradeoffs & what I'd improve with more time

- **Code-gen over text-to-SQL**: pandas code-gen was chosen over a
  SQL/SQLite approach because multi-step questions (e.g. "which region grew
  fastest") are easier for an LLM to express correctly as a few lines of
  pandas than as a single SQL query. The tradeoff is a larger attack surface
  to sandbox — SQL is naturally safer to execute untrusted.
- **Sandboxing is allow-list based, not a true sandbox**: `exec()` with a
  restricted `__builtins__` and a regex pre-filter stops the obvious escape
  routes (imports, file I/O, dunders) but is not equivalent to running in a
  separate process or container. With more time I'd move execution into a
  subprocess with a hard timeout and no filesystem/network access, or use a
  proper sandboxing library (e.g. `RestrictedPython`).
- **No retry/self-correction loop**: if the generated code throws an
  exception (e.g. a wrong column name), the agent currently surfaces the
  error rather than feeding it back to the LLM to retry. Adding one retry
  with the traceback in context would fix most of these automatically.
- **Schema summary is static per run**: for very wide datasets (50+ columns)
  the schema description sent to the LLM would need to be truncated or
  summarized further to stay within context limits.
- **No chart output**: the brief allows a table/figure as the "shown work";
  this implementation shows the pandas result (often a Series/table) rather
  than rendering an actual chart. A quick win would be piping DataFrame
  results through `matplotlib` when the question implies a trend.
- **Single dataset per run**: the agent doesn't yet handle joining multiple
  CSVs or switching datasets mid-session.

## Files

```
csv_qa_agent/
├── agent.py                          # core agent (schema builder, code-gen, sandboxed exec, CLI)
├── app.py                            # Streamlit interactive web UI, built on agent.py
├── requirements.txt
├── sample_data/
│   └── sales_data.csv                # sample dataset
└── sample_qa/
    ├── questions.txt                 # the 10 test questions
    └── questions_and_answers.json    # questions + generated code + computed answers
```