"""CiteGuard Streamlit UI Application.

A three-tab interface for:
1. Document Management - PDF upload and ingestion
2. Ask CiteGuard - Query interface with citation display
3. Evaluation Dashboard - Benchmark results display
"""

import os
import re
import time
from typing import Optional

import requests
import streamlit as st

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "60"))

# Page configuration
st.set_page_config(
    page_title="CiteGuard - Citation-Verified RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def make_request(
    endpoint: str,
    method: str = "GET",
    json_data: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = REQUEST_TIMEOUT,
) -> tuple[int, dict]:
    """Make HTTP request to the API backend.

    Returns:
        tuple: (status_code, response_dict)
    """
    url = f"{API_BASE_URL}{endpoint}"

    default_headers = {"Content-Type": "application/json"}
    if headers:
        default_headers.update(headers)

    try:
        response = requests.request(
            method=method,
            url=url,
            json=json_data,
            headers=default_headers,
            timeout=timeout,
        )
        return response.status_code, response.json()
    except requests.exceptions.ConnectionError:
        return 0, {"detail": "Cannot connect to API backend. Is the server running?"}
    except requests.exceptions.Timeout:
        return 0, {"detail": f"Request timed out after {timeout} seconds"}
    except requests.exceptions.JSONDecodeError:
        return 0, {"detail": "Invalid JSON response from server"}
    except Exception:
        return 0, {"detail": "Unexpected error occurred"}


def check_api_health() -> bool:
    """Check if the API backend is accessible."""
    status, _ = make_request("/health")
    return status == 200


def normalize_markdown(text: str) -> str:
    """Normalize escaped markdown formatting delimiters while preserving code blocks and backslashes."""
    if not isinstance(text, str):
        return text
    # Unescape escaped markdown bold \*\* -> **
    text = re.sub(r'\\\*\\\*', '**', text)
    # Unescape escaped markdown italic \_ -> _
    text = re.sub(r'(?<!\\)\\_', '_', text)
    return text


# ============================================================================
# Tab 1: Document Management
# ============================================================================

def render_document_tab():
    """Render the Document Management tab."""
    st.header("📄 Document Management")
    st.markdown("Upload PDF documents to build your CiteGuard corpus.")

    # API Health check
    if not check_api_health():
        st.warning("⚠️ API backend is not responding. Please check if the server is running.")
        st.info(f"API base URL: `{API_BASE_URL}`")
        return

    st.success("✅ API backend is running")

    # Upload section
    st.subheader("Upload Documents")
    st.markdown(
        "PDF files must be valid, under 20MB per file (combined payload under 100MB), and will be processed into searchable chunks."
    )

    uploaded_files = st.file_uploader(
        label="Select PDF files to upload",
        type=["pdf"],
        accept_multiple_files=True,
        help="Maximum file size: 20 MB per file, combined payload under 100 MB",
    )

    if uploaded_files:
        # Admin key input - password masked
        admin_key = st.text_input(
            "Admin API Key",
            type="password",
            placeholder="Enter your admin API key",
            help="Required for document ingestion authentication.",
            key="ingestion_admin_key",
        )

        # Count files
        valid_files = 0
        for uploaded_file in uploaded_files:
            # Check file size
            file_size = len(uploaded_file.getvalue())
            if file_size > 20 * 1024 * 1024:  # 20 MB
                st.error(f"❌ {uploaded_file.name} exceeds 20 MB limit ({file_size / 1024 / 1024:.1f} MB)")
            else:
                valid_files += 1

        if valid_files > 0:
            st.info(f"Found {valid_files} valid PDF file(s) to upload")

            if st.button("🔍 Ingest Documents", type="primary", use_container_width=True):
                # Validate admin key
                if not admin_key.strip():
                    st.error("Please enter your Admin API Key.")
                    return

                with st.spinner("Processing documents..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    # Create request with admin key
                    headers = {"X-Admin-Key": admin_key}

                    # Upload files one by one to show progress
                    files = []
                    for i, uploaded_file in enumerate(uploaded_files):
                        file_content = uploaded_file.read()
                        if len(file_content) <= 20 * 1024 * 1024:
                            files.append((
                                "files",
                                (uploaded_file.name, file_content, "application/pdf")
                            ))
                        progress_bar.progress((i + 1) / len(uploaded_files))
                        status_text.text(f"Preparing {uploaded_file.name}...")

                    progress_bar.progress(1.0)
                    status_text.text("Sending to API...")

                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/ingest",
                            files=files,
                            headers=headers,
                            timeout=REQUEST_TIMEOUT,
                        )

                        if response.status_code == 200:
                            result = response.json()
                            if result.get("success"):
                                st.success(f"✅ Documents ingested successfully")

                                if result.get("corpus_updated"):
                                    st.info(f"📊 Total chunks created: {result.get('total_chunks', 0)}")
                            else:
                                st.error("❌ Document ingestion failed. Please try again.")
                        elif response.status_code == 401:
                            st.error("❌ Invalid admin API key. Check your credentials.")
                        elif response.status_code == 400:
                            st.error("❌ Invalid upload. Please check your PDF files and try again.")
                        elif response.status_code >= 500:
                            st.error("❌ Server error. Please try again later.")
                        else:
                            st.error("❌ Ingestion request failed. Please try again.")

                    except requests.exceptions.ConnectionError:
                        st.error("❌ Cannot connect to API backend. Is the server running?")
                    except requests.exceptions.Timeout:
                        st.error(f"❌ Request timed out after {REQUEST_TIMEOUT} seconds")
                    except Exception:
                        st.error(f"❌ An unexpected error occurred. Please try again.")
                    finally:
                        progress_bar.empty()
                        status_text.empty()

    # Sample Documents section (renamed from Corpus Status)
    st.markdown("---")
    st.subheader("Sample Documents Available")

    # List sample PDFs available (not necessarily indexed)
    sample_docs_dir = os.getenv("SAMPLE_DOCS_DIR", "data/sample_docs")
    if os.path.exists(sample_docs_dir):
        pdf_files = [f for f in os.listdir(sample_docs_dir) if f.endswith(".pdf")]
        if pdf_files:
            st.info(f"📁 {len(pdf_files)} sample document(s) available in the data folder")
            for pdf in pdf_files:
                st.caption(f"  • {pdf}")
        else:
            st.info("No sample documents found.")
    else:
        st.info("Sample documents directory not found.")


# ============================================================================
# Tab 2: Ask CiteGuard
# ============================================================================

def render_query_tab():
    """Render the Ask CiteGuard tab."""
    st.header("🔍 Ask CiteGuard")
    st.markdown("Query your document corpus and receive answers with explicit citations.")

    # API Health check
    if not check_api_health():
        st.warning("⚠️ API backend is not responding. Please check if the server is running.")
        st.info(f"API base URL: `{API_BASE_URL}`")
        return

    st.success("✅ API backend is running")

    # Query form
    with st.form(key="query_form", clear_on_submit=True):
        query = st.text_area(
            "Question",
            placeholder="What is the SLA uptime guarantee for Standard Tier?",
            height=100,
            help="Enter your question about the uploaded documents (3-1000 characters)",
        )

        col1, col2 = st.columns(2)
        with col1:
            mode = st.radio(
                "Retrieval Mode",
                options=["hybrid_rerank", "naive"],
                format_func=lambda x: "Hybrid (Recommended)" if x == "hybrid_rerank" else "Simple",
                help="Hybrid mode uses dense + sparse search with reranking. Simple mode is faster.",
            )
        with col2:
            use_cache = st.checkbox(
                "Use Semantic Cache",
                value=True,
                help="Cache allows faster responses for similar queries",
            )

        submitted = st.form_submit_button("🚀 Ask CiteGuard", type="primary", use_container_width=True)

    if submitted:
        if not query or len(query.strip()) < 3:
            st.error("❌ Please enter a valid question (minimum 3 characters)")
            return

        # Execute query
        with st.spinner("Searching documents..."):
            start_time = time.time()

            status_code, response = make_request(
                "/query",
                method="POST",
                json_data={
                    "query": query.strip(),
                    "mode": mode,
                    "use_cache": use_cache,
                },
            )

        # Display results
        if status_code == 200 and isinstance(response, dict):
            result = response.get("response", {})

            # Answer display
            st.markdown("---")
            st.subheader("Answer")

            if result.get("is_supported"):
                answer = normalize_markdown(result.get("answer", "No answer provided"))
                st.markdown(answer)

                # Confidence indicator - validate before displaying
                confidence = result.get("confidence_score")
                if confidence is not None:
                    try:
                        conf_float = float(confidence)
                        if 0.0 <= conf_float <= 1.0:
                            st.progress(conf_float, text=f"Confidence: {conf_float:.1%}")
                        else:
                            st.caption(f"Confidence score: {confidence}")
                    except (ValueError, TypeError):
                        st.caption("Confidence score unavailable.")
                else:
                    st.caption("Confidence score unavailable.")

                # Citations
                citations = result.get("citations", [])
                if citations:
                    # Deduplicate exact duplicate citations based on (source_file, page_number, chunk_id)
                    seen_cites = set()
                    unique_citations = []
                    for cit in citations:
                        identity = (
                            cit.get('source_file'),
                            cit.get('page_number'),
                            cit.get('chunk_id')
                        )
                        if identity not in seen_cites:
                            seen_cites.add(identity)
                            unique_citations.append(cit)
                    citations = unique_citations

                    st.markdown("### Citations")
                    for i, citation in enumerate(citations, 1):
                        with st.expander(f"📄 Source {i}: {citation.get('source_file', 'Unknown')}", expanded=False):
                            st.markdown(f"**Page {citation.get('page_number', '?')}**")
                            st.markdown(f"Chunk ID: `{citation.get('chunk_id', 'N/A')}`")
                            st.markdown(f"**Excerpt:** {citation.get('excerpt', 'No excerpt')}")
            else:
                st.warning("⚠️ **Answer not supported by provided documents**")
                abstention_reason = result.get("abstention_reason", "Insufficient evidence in provided documents.")
                st.info(abstention_reason)

            # Metadata
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Cache Hit", "Yes ✅" if response.get("cache_hit", False) else "No ❌")
            with col2:
                st.metric("Latency", f"{response.get('latency_ms', 0):.0f} ms")
            with col3:
                st.metric("Retrieval Time", f"{response.get('retrieval_ms', 0):.0f} ms")
            with col4:
                st.metric("Mode", response.get("pipeline_mode", "N/A").replace("_", " ").title())
        elif status_code == 503:
            st.error("❌ Service unavailable - document index not loaded. Upload PDFs in the Document Management tab first.")
        else:
            st.error("❌ Query request failed. Please try again.")


# ============================================================================
# Tab 3: Evaluation Dashboard
# ============================================================================

def render_evaluation_tab():
    """Render the Evaluation Dashboard tab."""
    st.header("📊 Evaluation Dashboard")
    st.markdown("View benchmark results and performance metrics.")

    # Check if evaluation results exist
    results_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "evals",
        "results",
        "latest_benchmark.json"
    )
    reports_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "evals",
        "reports",
        "latest_benchmark.json"
    )

    if os.path.exists(results_path):
        report_path = results_path
    elif os.path.exists(reports_path):
        report_path = reports_path
    else:
        report_path = None

    if not check_api_health():
        st.warning("⚠️ API backend is not responding.")
        st.info("Evaluation dashboard requires running API server and evals infrastructure.")

    if report_path and os.path.exists(report_path):
        import json
        import pandas as pd

        with open(report_path) as f:
            results = json.load(f)

        st.success("✅ Loaded benchmark results")

        # Summary metrics - show "Not yet evaluated" for missing values
        st.subheader("Overall Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            total_queries = results.get("total_queries")
            if total_queries is not None:
                st.metric("Total Queries", total_queries)
            else:
                st.metric("Total Queries", "N/A")
        with col2:
            accuracy = results.get("accuracy", results.get("citation_accuracy"))
            if accuracy is not None and isinstance(accuracy, (int, float)):
                st.metric("Accuracy", f"{accuracy * 100:.1f}%")
            else:
                st.metric("Accuracy", "Not yet evaluated")
        with col3:
            abstention_acc = results.get("abstention_accuracy")
            if abstention_acc is not None and isinstance(abstention_acc, (int, float)):
                st.metric("Abstention Accuracy", f"{abstention_acc * 100:.1f}%")
            else:
                st.metric("Abstention Accuracy", "Not yet evaluated")

        # Detailed results table
        if "cases" in results and results["cases"]:
            st.subheader("Detailed Results")
            df_data = []
            for case in results["cases"]:
                df_data.append({
                    "ID": case.get("id", ""),
                    "Category": case.get("category", ""),
                    "Query": case.get("query", ""),
                    "Predicted": case.get("predicted_answer", ""),
                    "Expected": case.get("expected_answer", ""),
                    "Correct": case.get("is_correct", False),
                })
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True, hide_index=True)

        # Download option
        st.download_button(
            label="📥 Download Results (JSON)",
            data=json.dumps(results, indent=2),
            file_name="benchmark_results.json",
            mime="application/json",
        )
    else:
        st.info("📊 No evaluation results available.")

        st.markdown("""
        ### Evaluation Results Not Yet Available

        Evaluation results require running the evaluation harness:

        ```bash
        # Run benchmarks against the API
        pytest tests/test_stage4_evals.py -v
        ```

        Results will appear in `evals/results/latest_benchmark.json` after running evaluations.
        """)

        # Show golden dataset info if available
        golden_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "evals",
            "datasets",
            "golden_dataset.json"
        )

        if os.path.exists(golden_path):
            import json
            with open(golden_path) as f:
                golden_data = json.load(f)

            cases = golden_data.get("cases", [])
            st.subheader("Golden Dataset Examples (Not Benchmark Results)")
            st.info(f"{len(cases)} benchmark questions defined in golden_dataset.json")
            st.markdown(
                "**Note:** These are test cases, not actual evaluation results. "
                "Run the evaluation harness to generate real benchmark metrics."
            )

            # Display query categories
            categories = {}
            for case in cases:
                cat = case.get("category", "unknown")
                categories[cat] = categories.get(cat, 0) + 1

            st.markdown("**Query Distribution by Category:**")
            for cat, count in sorted(categories.items()):
                st.markdown(f"  • {cat}: {count} queries")

            # Sample queries - clearly marked as examples
            if st.checkbox("Show sample benchmark questions (examples)"):
                st.markdown("**Sample Questions (Golden Dataset Examples):**")
                for case in cases[:10]:
                    st.markdown(f"  • {case.get('query', 'N/A')}")


# ============================================================================
# Main App
# ============================================================================

def main():
    """Main entry point for the Streamlit application."""
    st.title("📄 CiteGuard - Citation-Verified RAG Engine")
    st.markdown(
        "Interactive query interface with document grounding and explicit citations."
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.markdown(f"**API:** `{API_BASE_URL}`")
        st.markdown(f"**Timeout:** {REQUEST_TIMEOUT}s")

        if st.button("🔄 Refresh Connection Status"):
            st.rerun()

        st.markdown("---")
        st.markdown("**Tabs:**")
        st.markdown("1. **Document Management** - Upload PDFs")
        st.markdown("2. **Ask CiteGuard** - Query interface")
        st.markdown("3. **Evaluation Dashboard** - Benchmark results")

        st.markdown("---")
        st.markdown("Need API running? Start with:")
        st.code("uvicorn app.main:app --host 0.0.0.0 --port 8000", language="bash")

    # Tab selection
    tab1, tab2, tab3 = st.tabs([
        "📄 Document Management",
        "🔍 Ask CiteGuard",
        "📊 Evaluation Dashboard",
    ])

    with tab1:
        render_document_tab()

    with tab2:
        render_query_tab()

    with tab3:
        render_evaluation_tab()


if __name__ == "__main__":
    main()