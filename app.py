# app.py
# Document Intelligence Pipeline — Full Wired UI
# Run with: streamlit run app.py

import streamlit as st
import base64
import json
import logging

from pipeline_manager import PipelineManager

# ── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Document Intelligence Pipeline",
    page_icon="✨",
    layout="centered"
)

# ==========================================
# 2. BACKGROUND IMAGE INJECTION (Base64)
# ==========================================
try:
    with open("image_0.jpg", "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()

    st.markdown(f"""
    <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/jpeg;base64,{encoded_string}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            
        }}
        .block-container {{
            background-color: rgba(0, 0, 0, 0.45);
            border-radius: 20px;
            padding: 3rem !important;
            padding-top: 5rem !important;
            backdrop-filter: blur(10px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }}
        h1, h2, h3, h4, h5, h6, label, .stMarkdown, .stCaption {{
            color: #d4af37 !important;
            font-weight: bold;
        }}
        textarea::placeholder {{
            color: #ede8dc !important;
            opacity: 0.8;
            font-style: italic;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] small {{
            color: #ede8dc !important;
            opacity: 0.8;
            font-size: 0.85rem !important;
        }}
        .stButton > button {{
            height: 3.5rem;
            font-size: 1.2rem !important;
            font-weight: bold;
            background-color: #d4af37 !important;
            border-color: #d4af37 !important;
            color: #1a1208 !important;
            transition: all 0.3s ease-in-out;
        }}
        .stButton > button:hover {{
            background-color: transparent !important;
            color: #d4af37 !important;
            border: 2px solid #d4af37 !important;
        }}
        /* Output text area styling */
        .output-box {{
            background-color: rgba(0, 0, 0, 0.3);
            border: 1px solid #d4af37;
            border-radius: 10px;
            padding: 1.5rem;
            color: #ede8dc;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            white-space: pre-wrap;
            word-break: break-word;
            line-height: 1.6;
        }}
    </style>
    """, unsafe_allow_html=True)

except FileNotFoundError:
    st.error("❌ ERROR: image_0.jpg was not found in the same folder as app.py.")

# ==========================================
# 3. FORMAT OPTIONS
# ==========================================
FORMAT_OPTIONS = [
    "Slack Message (Scannable)",
    "Professional Email",
    "Executive Summary",
    "Bullet Points & Citations",
    "Formal Report",
    "Raw System Data (JSON)",
    "Meeting Minutes",
    "WhatsApp Message",
    "Key-Value Pairs",
]

# ==========================================
# 4. SESSION STATE
# ==========================================
if "processed"   not in st.session_state: st.session_state.processed   = False
if "result_data" not in st.session_state: st.session_state.result_data = None
if "error"       not in st.session_state: st.session_state.error       = None

# ==========================================
# 5. HEADER
# ==========================================
st.markdown(
    """
    <div style='text-align: center; padding-bottom: 2rem;'>
        <h1 style='font-size: 3.5rem; margin-bottom: 0;'>✨ Document Intelligence</h1>
        <p style='font-size: 1.2rem;'>AI-Powered Extraction · Zero Hallucinations · Verbatim Citations</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 6. CONTROL CENTER
# ==========================================
st.subheader("1. Source Document")
uploaded_file = st.file_uploader(
    "Upload PDF Document",
    type=["pdf"],
    label_visibility="collapsed"
)

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

st.subheader("2. What are you looking for in the document?")
query_input = st.text_area(
    "Query",
    placeholder=(
        "e.g. Find all revenue figures and growth percentages...\n"
        "e.g. Extract all termination and liability clauses...\n"
        "e.g. Summarise the key risks mentioned in this document..."
    ),
    height=150,
    label_visibility="collapsed"
)

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

st.subheader("3. Export Format")
selected_format = st.selectbox(
    "Select Output Format",
    options=FORMAT_OPTIONS,
    index=0,
    label_visibility="collapsed"
)

st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)

# Disable run button if no file uploaded or no query entered
run_ready   = bool(uploaded_file and query_input and query_input.strip())
run_button  = st.button(
    "🚀 RUN PIPELINE",
    type="primary",
    disabled=not run_ready,
    use_container_width=True
)

# Hint message when button is disabled
if not uploaded_file:
    st.markdown(
        "<p style='text-align:center;color:#d4af37;opacity:0.6;font-size:0.85rem;'>"
        "Upload a PDF to enable the pipeline.</p>",
        unsafe_allow_html=True
    )
elif not query_input or not query_input.strip():
    st.markdown(
        "<p style='text-align:center;color:#d4af37;opacity:0.6;font-size:0.85rem;'>"
        "Enter a query to enable the pipeline.</p>",
        unsafe_allow_html=True
    )

st.divider()

# ==========================================
# 7. PIPELINE EXECUTION
# ==========================================
if run_button and run_ready:

    # Reset previous state
    st.session_state.processed   = False
    st.session_state.result_data = None
    st.session_state.error       = None

    with st.status("Executing Intelligence Pipeline...", expanded=True) as status:
        try:
            st.write("▸ **NODE 1:** Validating file and extracting text...")
            st.write("▸ **NODE 2:** Sanitising — stripping boilerplate and blank pages...")
            st.write("▸ **NODE 3:** Chunking document into overlapping windows...")
            st.write("▸ **NODE 4:** Sending to Gemini AI for targeted extraction...")
            st.write("▸ **NODE 5:** Formatting output...")

            # ── SINGLE PIPELINE CALL ───────────────────────────────────────
            # PipelineManager wires all 5 nodes together.
            # This single call runs the entire pipeline end-to-end.
            pipeline = PipelineManager()
            result   = pipeline.run(
                uploaded_file_bytes = uploaded_file.getvalue(),
                filename            = uploaded_file.name,
                user_query          = query_input,
                selected_format     = selected_format,
            )

            st.session_state.result_data = result
            st.session_state.processed   = True

            status.update(
                label=f"✅ Pipeline Complete — {len(result.extraction.findings)} finding(s) extracted.",
                state="complete",
                expanded=False
            )

        except EnvironmentError as e:
            # API key missing — tell the user exactly what to do
            st.session_state.error = str(e)
            status.update(label="❌ Configuration Error", state="error", expanded=False)

        except ValueError as e:
            # Bad input, unsupported format, empty document etc.
            st.session_state.error = str(e)
            status.update(label="❌ Pipeline Error", state="error", expanded=False)

        except Exception as e:
            # Unexpected error
            st.session_state.error = f"Unexpected error: {type(e).__name__}: {str(e)}"
            status.update(label="❌ Pipeline Failed", state="error", expanded=False)

# ==========================================
# 8. ERROR DISPLAY
# ==========================================
if st.session_state.error:
    st.error(f"❌ {st.session_state.error}")

# ==========================================
# 9. RESULTS DISPLAY
# ==========================================
if st.session_state.processed and st.session_state.result_data:
    result = st.session_state.result_data

    # ── METRICS STRIP ──────────────────────────────────────────────────────
    st.subheader("📊 Pipeline Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pages Parsed",  result.total_pages)
    m2.metric("Pages Kept",    result.pages_kept)
    m3.metric("Chunks",        result.total_chunks)
    m4.metric("Findings",      len(result.extraction.findings))
    m5.metric("Time",          f"{result.processing_time_seconds}s")

    st.divider()

    # ── FILTER REPORT WARNING ──────────────────────────────────────────────
    # Warn the user if pages were dropped during sanitation
    if result.filter_report:
        dropped = result.filter_report.stats.total_dropped
        scanned = result.filter_report.stats.dropped_scan
        if scanned > 0:
            st.warning(
                f"⚠️ {scanned} scanned/image page(s) were detected and skipped — "
                f"OCR is not yet supported. Results may be incomplete."
            )

    # ── NO FINDINGS WARNING ────────────────────────────────────────────────
    if not result.extraction.findings:
        st.warning(
            "⚠️ No findings were extracted. "
            "Try rephrasing your query or check that the document contains relevant content."
        )

    # ── FORMATTED OUTPUT ───────────────────────────────────────────────────
    st.subheader(f"📄 Output: {selected_format}")

    # Display formatted output in a styled box
    st.markdown(
        f"<div class='output-box'>{result.formatted_output}</div>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # ── DOWNLOAD BUTTON ────────────────────────────────────────────────────
    # Determine file extension based on selected format
    # ext  = "json" if selected_format == "Raw System Data (JSON)" else "txt"
    # mime = "application/json" if ext == "json" else "text/plain"

    # st.download_button(
    #     label=f"💾 Download as .{ext}",
    #     data=result.formatted_output.encode("utf-8"),
    #     file_name=f"intelligence_output.{ext}",
    #     mime=mime,
    #     use_container_width=True
    # )

    st.divider()

    # ── RAW FINDINGS EXPANDER ──────────────────────────────────────────────
    # Always available so the user can inspect the raw extracted data
    with st.expander("🔍 View Raw Findings"):
        for i, f in enumerate(result.extraction.findings, 1):
            st.markdown(f"**{i}. {f.finding}**")
            st.caption(
                f"Page {f.page_number}  |  Confidence {f.confidence:.0%}"
            )
            st.info(f'"{f.verbatim_quote}"')
            st.markdown("---")

elif not run_button and not st.session_state.processed:
    st.markdown(
        "<div style='text-align: center; color: rgba(255,255,255,0.5); margin-top: 2rem;'>"
        "Awaiting document upload and query...</div>",
        unsafe_allow_html=True
    )