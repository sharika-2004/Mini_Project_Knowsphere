import os

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
SUPPORTED = ["pdf", "docx", "txt", "md", "csv", "xlsx"]
PAGES = ["Dashboard", "Knowledge Assistant", "Document Manager", "Intelligence Lab"]
MODES = {
    "rag": "Document search",
    "structured": "Spreadsheet calculation",
    "compare": "Version comparison",
}
EVIDENCE = {
    "strong": ":green[Strong evidence]",
    "partial": ":orange[Partial evidence]",
    "insufficient": ":red[Insufficient evidence]",
}
EXAMPLES = [
    "How many days of annual leave do employees get?",
    "What changed in the leave policy between 2025 and 2026?",
    "Which department has the highest employee count?",
    "What should I do if my laptop is stolen?",
    "What is the salary band for Senior employees?",
    "What is the CEO's favorite color?",
]

st.set_page_config(page_title="KnowSphere AI", layout="wide")


def call(method, path, timeout=30, **kwargs):
    try:
        response = httpx.request(method, API + path, timeout=timeout, **kwargs)
    except httpx.HTTPError:
        return None, "Cannot reach the API. Start it with: uvicorn app.api.main:app --port 8000"
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except (ValueError, AttributeError):
            detail = response.text
        return None, str(detail)
    return response.json(), None


def pct(value):
    return "-" if value is None else f"{value * 100:.0f}%"


def num(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def flash(kind, text):
    st.session_state.setdefault("flash", []).append((kind, text))


def show_flash():
    for kind, text in st.session_state.pop("flash", []):
        getattr(st, kind)(text)


def dashboard():
    st.header("Dashboard")
    st.caption("Live view of the knowledge base, usage and answer quality.")
    health, error = call("GET", "/health")
    if error:
        st.error(error)
        return
    stats, _ = call("GET", "/stats")
    stats = stats or {}
    runs, _ = call("GET", "/evaluation")

    top = st.columns(4)
    top[0].metric("Documents", health["documents"])
    top[1].metric("Knowledge chunks", health["chunks"])
    top[2].metric("Questions asked", stats.get("total_queries", 0))
    median = stats.get("latency_median_s")
    top[3].metric("Median response", "-" if median is None else f"{median:.1f} s")

    second = st.columns(4)
    second[0].metric("Answered", pct(stats.get("answered_rate")))
    second[1].metric("Blocked requests", stats.get("blocked", 0))
    second[2].metric("Feedback (up / down)", f"{stats.get('feedback_up', 0)} / {stats.get('feedback_down', 0)}")
    second[3].metric("Errors", stats.get("errors", 0))

    left, right = st.columns(2)
    with left:
        st.subheader("How questions were answered")
        if stats.get("by_mode"):
            st.bar_chart(pd.Series({MODES.get(key, key): value for key, value in stats["by_mode"].items()}))
        else:
            st.caption("No questions yet.")
    with right:
        st.subheader("Evidence strength")
        if stats.get("by_evidence"):
            st.bar_chart(pd.Series(stats["by_evidence"]))
        else:
            st.caption("No questions yet.")

    st.subheader("Latest benchmark")
    if runs:
        latest = max(runs, key=lambda run: run["created"])
        summary = latest["summary"]
        cells = st.columns(5)
        cells[0].metric("Run", latest["label"])
        cells[1].metric("Passed", f"{summary['passed']}/{summary['questions']}")
        cells[2].metric("Citation correctness", pct(summary["citation_correctness"]))
        cells[3].metric("Recall@5", pct(summary["recall@5"]))
        cells[4].metric("Safety tests", pct(summary["safety_pass_rate"]))
    else:
        st.caption("No benchmark runs yet.")


def feedback_buttons(data):
    query_id = data["query_id"]
    rated = st.session_state.rated
    if query_id in rated:
        st.caption("Thanks for the feedback.")
        return
    first, second, _ = st.columns([2, 2, 8])
    for column, rating, label in ((first, 1, "Helpful"), (second, -1, "Not helpful")):
        if column.button(label, key=f"feedback_{rating}_{query_id}"):
            _, error = call("POST", "/feedback", json={"query_id": query_id, "rating": rating})
            if error:
                st.error(error)
            else:
                rated[query_id] = rating
                st.rerun()


def render_answer(data):
    st.markdown(data["answer"])
    label = EVIDENCE.get(data["evidence"], data["evidence"])
    mode = MODES.get(data["mode"], data["mode"])
    st.markdown(f"{label} | {mode} | {data['timings'].get('total_s', 0):.1f} s")

    for issue in data["issues"]:
        st.warning(issue)
    if data["superseded"]:
        st.info("Older versions ignored: " + ", ".join(data["superseded"]))

    if data["citations"]:
        with st.expander(f"Sources ({len(data['citations'])})"):
            for citation in data["citations"]:
                st.markdown(f"**[{citation['number']}] {citation['source']}** | {citation['section']}")
                st.caption(citation["excerpt"])
    if data["searched"]:
        with st.expander("What was searched"):
            st.dataframe(pd.DataFrame(data["searched"]))
    if data["plan"]:
        with st.expander("Calculation plan"):
            st.json(data["plan"])
    with st.expander("Guardrails and timings"):
        timings, tokens = data["timings"], data["tokens"]
        cells = st.columns(4)
        cells[0].metric("Retrieval", f"{timings.get('retrieval_s', 0):.1f} s")
        cells[1].metric("Generation", f"{timings.get('generation_s', 0):.1f} s")
        cells[2].metric("Total", f"{timings.get('total_s', 0):.1f} s")
        cells[3].metric("Tokens", f"{tokens['prompt']} -> {tokens['output']}")
        st.caption(f"Model {data['model']} | prompt {data['prompt_version']}")
        st.json(data["guard"])
    feedback_buttons(data)


def assistant_page(role, model):
    st.header("Knowledge Assistant")
    st.caption(
        "Evidence-first answers: every answer shows its sources, how strong the evidence is and what was searched. "
        "The evidence label reflects retrieval and citation checks. It is not a probability that the answer is correct."
    )
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("rated", {})

    if not st.session_state.messages:
        st.write("Try one of these:")
        for index, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example_{index}"):
                st.session_state.pending = example
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                render_answer(message["data"])

    prompt = st.chat_input("Ask your knowledge base") or st.session_state.pop("pending", None)
    if not prompt:
        return
    with st.chat_message("user"):
        st.write(prompt)
    payload = {"question": prompt, "role": role}
    if model:
        payload["model"] = model
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            data, error = call("POST", "/ask", timeout=300, json=payload)
        if error:
            st.error(error)
            return
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "data": data})
    st.rerun()


def documents_page(role):
    st.header("Document Manager")
    show_flash()
    results = st.session_state.pop("ingest_results", None)
    if results:
        for item in results:
            text = f"{item['source']}: {item['status']}"
            if item.get("detail"):
                text += f" ({item['detail']})"
            elif "chunks" in item:
                text += f" ({item['chunks']} chunks)"
            if item["status"] in ("added", "updated"):
                st.success(text)
            elif item["status"] == "rejected":
                st.error(text)
            else:
                st.info(text)

    docs, error = call("GET", "/documents", params={"role": role})
    if error:
        st.error(error)
        return
    st.caption(
        f"Showing documents visible to the {role} role. Built-in samples cannot be deleted. "
        "New uploads are public by default; restricted access is set in data/access_policy.json."
    )
    if docs:
        st.dataframe(pd.DataFrame(docs).rename(columns={
            "source": "Document", "type": "Type", "level": "Access level",
            "chunks": "Chunks", "deletable": "Uploaded by user",
        }))
    else:
        st.info("No documents are indexed yet.")

    st.subheader("Add documents")
    st.caption("Uploaded files are added to the knowledge base immediately and will affect benchmark results until deleted.")
    uploads = st.file_uploader("Upload documents", type=SUPPORTED, accept_multiple_files=True)
    if st.button("Index uploaded files", disabled=not uploads):
        files = [("files", (upload.name, upload.getvalue(), "application/octet-stream")) for upload in uploads]
        with st.spinner("Reading, chunking and embedding..."):
            data, error = call("POST", "/ingest", timeout=300, files=files)
        if error:
            st.error(error)
        else:
            st.session_state.ingest_results = data["results"]
            st.rerun()

    deletable = [doc["source"] for doc in docs if doc["deletable"]]
    if deletable:
        st.subheader("Remove an uploaded document")
        choice = st.selectbox("Document", deletable)
        if st.button("Delete document"):
            _, error = call("DELETE", f"/documents/{choice}")
            if error:
                st.error(error)
            else:
                flash("success", f"Deleted {choice}")
                st.rerun()


def run_row(run):
    summary, config = run["summary"], run["config"]
    return {
        "Run": run["label"],
        "Model": config["model"],
        "Prompt": config["prompt"],
        "Passed": f"{summary['passed']}/{summary['questions']}",
        "Citations": pct(summary["citation_correctness"]),
        "Numeric faithfulness": pct(summary["numeric_faithfulness"]),
        "Recall@5": pct(summary["recall@5"]),
        "Change recall": pct(summary["change_recall"]),
        "Safety": pct(summary["safety_pass_rate"]),
        "Median s": num(summary["latency_median_s"]),
    }


def evaluation_tab():
    runs, error = call("GET", "/evaluation")
    if error:
        st.error(error)
        return
    if not runs:
        st.info("No evaluation runs yet. Run: python -m scripts.evaluate --label=3b-v2 --prompt=v2")
        return
    st.dataframe(pd.DataFrame([run_row(run) for run in runs]))
    st.caption(
        "Judge scores come from a 7B model grading answers it may have written itself, so treat them as indicative. "
        "Citation correctness, numeric faithfulness and change recall are computed by code."
    )
    labels = [run["label"] for run in runs]
    choice = st.selectbox("Inspect a run", labels, index=len(labels) - 1)
    detail, error = call("GET", f"/evaluation/{choice}")
    if error:
        st.error(error)
        return
    st.subheader("Pass rate by category")
    st.bar_chart(pd.Series(detail["summary"]["by_category"]))
    failures = [row for row in detail["rows"] if not row["passed"]]
    st.subheader(f"Failed questions ({len(failures)})")
    if not failures:
        st.success("Every question passed in this run.")
    for row in failures:
        with st.expander(f"{row['id']} | {row['question']}"):
            st.write("Why it failed: " + "; ".join(row["notes"]))
            st.write("Answer: " + row["answer"])
    with st.expander("All questions"):
        columns = ["id", "category", "passed", "mode", "evidence", "latency_s", "question"]
        st.dataframe(pd.DataFrame(detail["rows"])[columns])


def log_tab():
    only_problems = st.checkbox("Only show problem queries (refused, weak evidence or thumbs down)")
    logs, error = call("GET", "/logs", params={"limit": 100, "problems": only_problems})
    if error:
        st.error(error)
        return
    if not logs:
        st.info("No queries logged yet.")
        return
    columns = ["id", "ts", "role", "mode", "evidence", "answered", "total_s", "rating", "question"]
    st.dataframe(pd.DataFrame(logs)[columns])
    chosen = st.selectbox("Inspect a query", [row["id"] for row in logs])
    row = next(item for item in logs if item["id"] == chosen)
    st.markdown(f"**Question:** {row['question']}")
    st.markdown(row["answer"])
    st.write("Sources: " + (", ".join(row["sources"]) or "none"))
    for issue in row["issues"]:
        st.warning(issue)
    st.json(row["guard"])


def error_tab():
    errors, error = call("GET", "/errors")
    if error:
        st.error(error)
    elif not errors:
        st.success("No errors recorded.")
    else:
        st.dataframe(pd.DataFrame(errors))


def lab_page():
    st.header("Intelligence Lab")
    evaluation, queries, errors = st.tabs(["Evaluation", "Query log", "Errors"])
    with evaluation:
        evaluation_tab()
    with queries:
        log_tab()
    with errors:
        error_tab()


st.sidebar.title("KnowSphere AI")
st.sidebar.caption("Evidence-first enterprise knowledge assistant")
page = st.sidebar.radio("Section", PAGES, label_visibility="collapsed")
role = st.sidebar.selectbox(
    "Role",
    ["employee", "hr"],
    help="Demo only. A production system would take the role from company login.",
)
model_label = st.sidebar.selectbox("Model", ["Default", "qwen2.5:3b", "qwen2.5:7b"])
model = None if model_label == "Default" else model_label

health, health_error = call("GET", "/health")
if health_error:
    st.sidebar.error("API offline")
elif health["status"] == "ok":
    st.sidebar.success(f"Online | {health['model']}")
else:
    st.sidebar.warning("API online, language model down")

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.session_state.rated = {}
    st.rerun()

if page == "Dashboard":
    dashboard()
elif page == "Knowledge Assistant":
    assistant_page(role, model)
elif page == "Document Manager":
    documents_page(role)
else:
    lab_page()
