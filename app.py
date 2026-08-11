"""
Streamlit UI for the CSV / Data Q&A Agent.

Run with:
    streamlit run app.py
"""

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from agent import (
    Groq,
    answer_question,
    build_schema_description,
    load_dataframe,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


st.set_page_config(page_title="CSV Q&A Agent", page_icon="📊", layout="wide")

st.title("📊 CSV / Data Q&A Agent")
st.caption(
    "Ask plain-English questions about your data. The AI writes pandas code, "
    "your computer runs it, and you get a real computed answer — not a guess."
)

COLOR_SEQUENCE = px.colors.qualitative.Set2

TREND_WORDS = ("trend", "over time", "monthly", "quarterly", "yearly", "by month", "by year", "by date", "growth")
SHARE_WORDS = ("share", "percent", "proportion", "breakdown", "distribution", "split")

# ---------------------------------------------------------------------------
# Sidebar: API key + data source
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Setup")

    env_key = os.environ.get("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API key",
        value=env_key,
        type="password",
        help="Loaded automatically from your .env file if present. "
        "Get a free key at console.groq.com",
    )

    st.divider()
    st.header("Data source")
    uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    use_sample = st.checkbox(
        "Use sample sales data instead",
        value=not uploaded_file,
        disabled=bool(uploaded_file),
    )

    if st.session_state.get("history"):
        st.divider()
        if st.button("🗑️ Clear conversation"):
            st.session_state.history = []
            st.rerun()

# ---------------------------------------------------------------------------
# Load the dataframe
# ---------------------------------------------------------------------------
def parse_dates_in_place(frame: pd.DataFrame) -> None:
    for col in frame.columns:
        if "date" in col.lower():
            try:
                frame[col] = pd.to_datetime(frame[col])
            except (ValueError, TypeError):
                pass


df = None
load_error = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)
        parse_dates_in_place(df)
    except Exception as e:
        load_error = f"Could not read that file: {e}"
elif use_sample:
    sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "sales_data.csv")
    if os.path.exists(sample_path):
        df = load_dataframe(sample_path)
    else:
        load_error = "sample_data/sales_data.csv not found next to app.py."

if load_error:
    st.error(load_error)
    st.stop()

if df is None:
    st.info("Upload a CSV/Excel file or check 'Use sample sales data' in the sidebar to get started.")
    st.stop()

# Reset the Q&A history automatically when a genuinely different dataset is loaded,
# so old answers/charts don't linger next to a schema they no longer match.
dataset_fingerprint = (tuple(df.columns), df.shape)
if st.session_state.get("_dataset_fingerprint") != dataset_fingerprint:
    st.session_state["_dataset_fingerprint"] = dataset_fingerprint
    st.session_state["history"] = []

schema = build_schema_description(df)

# ---------------------------------------------------------------------------
# Dataset overview panel
# ---------------------------------------------------------------------------
numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

with st.expander(f"📄 Dataset overview — {df.shape[0]} rows × {df.shape[1]} columns", expanded=False):
    tab_preview, tab_stats, tab_quality = st.tabs(["Preview", "Summary stats", "Data quality"])

    with tab_preview:
        st.dataframe(df.head(20), use_container_width=True)

    with tab_stats:
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().T, use_container_width=True)
        else:
            st.write("No numeric columns to summarize.")

    with tab_quality:
        missing = df.isna().sum()
        missing = missing[missing > 0]
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Duplicate rows", int(df.duplicated().sum()))
        with col_b:
            st.metric("Columns with missing values", int((missing > 0).sum()))
        if len(missing):
            st.dataframe(missing.rename("missing count"), use_container_width=True)

# ---------------------------------------------------------------------------
# Session state for chat-style history
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []


def run_question(question: str):
    if not api_key:
        st.error("Enter your Groq API key in the sidebar first.")
        return
    if Groq is None:
        st.error("The `groq` package isn't installed. Run: pip install groq")
        return
    client = Groq(api_key=api_key)
    with st.spinner("Thinking…"):
        record = answer_question(client, df, schema, question, stringify_result=False)
    st.session_state.history.append(record)


# ---------------------------------------------------------------------------
# Dynamic suggested questions, generated from the actual columns loaded
# ---------------------------------------------------------------------------
def build_suggested_questions() -> list:
    suggestions = []
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    if numeric_cols and categorical_cols:
        suggestions.append(f"Which {categorical_cols[0]} has the highest total {numeric_cols[0]}?")
    if numeric_cols:
        suggestions.append(f"What is the average {numeric_cols[0]}?")
    if categorical_cols:
        suggestions.append(f"What is the breakdown of rows by {categorical_cols[0]}?")
    if date_cols and numeric_cols:
        suggestions.append(f"Show the monthly trend of {numeric_cols[0]} over time.")
    if len(numeric_cols) >= 2:
        suggestions.append(f"Is there a correlation between {numeric_cols[0]} and {numeric_cols[1]}?")

    return suggestions[:5]


if not st.session_state.history:
    st.markdown("##### Try asking:")
    cols = st.columns(2)
    for i, sug in enumerate(build_suggested_questions()):
        if cols[i % 2].button(sug, use_container_width=True):
            run_question(sug)

# ---------------------------------------------------------------------------
# Question input
# ---------------------------------------------------------------------------
question = st.chat_input("Ask a question about your data…")
if question:
    run_question(question)


# ---------------------------------------------------------------------------
# Chart-type selection: pick something sensible based on the question wording
# and the shape of the result, defaulting to a multicolor bar chart.
# ---------------------------------------------------------------------------
def pick_default_chart(question_text: str, result: pd.Series) -> str:
    q = question_text.lower()
    if any(w in q for w in TREND_WORDS):
        return "Line"
    if any(w in q for w in SHARE_WORDS) and len(result) <= 8:
        return "Pie"
    return "Bar"


def render_series(result: pd.Series, question_text: str, key_prefix: str):
    table = result.rename("value").reset_index()
    table.columns = [table.columns[0] or "category", "value"]

    st.dataframe(result.rename("value"), use_container_width=True)

    is_numeric = pd.api.types.is_numeric_dtype(result)
    if is_numeric and len(result) > 1:
        default_chart = pick_default_chart(question_text, result)
        chart_type = st.radio(
            "Chart type",
            ["Bar", "Line", "Pie"],
            index=["Bar", "Line", "Pie"].index(default_chart),
            horizontal=True,
            key=f"{key_prefix}_chart_type",
        )
        x_col, y_col = table.columns[0], table.columns[1]

        if chart_type == "Bar":
            fig = px.bar(table, x=x_col, y=y_col, color=x_col, color_discrete_sequence=COLOR_SEQUENCE)
        elif chart_type == "Line":
            fig = px.line(table, x=x_col, y=y_col, markers=True, color_discrete_sequence=COLOR_SEQUENCE)
        else:
            fig = px.pie(table, names=x_col, values=y_col, color_discrete_sequence=COLOR_SEQUENCE)

        fig.update_layout(showlegend=(chart_type == "Pie"), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "⬇️ Download this result as CSV",
        table.to_csv(index=False),
        file_name="result.csv",
        mime="text/csv",
        key=f"{key_prefix}_download",
    )


def render_dataframe(result: pd.DataFrame, key_prefix: str):
    st.dataframe(result, use_container_width=True)
    st.download_button(
        "⬇️ Download this result as CSV",
        result.to_csv(index=False),
        file_name="result.csv",
        mime="text/csv",
        key=f"{key_prefix}_download",
    )


# ---------------------------------------------------------------------------
# Render conversation history, most recent first
# ---------------------------------------------------------------------------
for i, record in enumerate(reversed(st.session_state.history)):
    key_prefix = f"q{i}"
    with st.chat_message("user"):
        st.write(record["question"])

    with st.chat_message("assistant"):
        if record["error"]:
            st.error(record["error"])
            continue

        result = record["result"]

        if isinstance(result, pd.DataFrame):
            render_dataframe(result, key_prefix)
        elif isinstance(result, pd.Series):
            render_series(result, record["question"], key_prefix)
        else:
            st.markdown(f"**Answer:** {result}")

        with st.expander("Show the pandas code that computed this"):
            st.code(record["code"], language="python")