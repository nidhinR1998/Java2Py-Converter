import streamlit as st
import asyncio
import os
import json
import time
import datetime
from dotenv import load_dotenv
from agents import run_conversion_pipeline, JavaFile

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Java2Py Enterprise Architect",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

load_dotenv()


# --- ASSETS ---
def load_lottie_url(url: str):
    try:
        with open(url, "r") as f:
            return json.load(f)
    except:
        return None


# --- ENTERPRISE DARK CSS THEME ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=JetBrains+Mono:wght@400;700&display=swap');

    /* 1. FORCE DARK BACKGROUNDS */
    .stApp { background-color: #0E1117 !important; font-family: 'Inter', sans-serif; }

    /* 2. TEXT COLORS */
    h1, h2, h3, h4, h5, h6, p, li, span, div, label { color: #C9D1D9 !important; }

    /* 3. CODE BLOCKS */
    .stCodeBlock, pre, div[data-testid="stCodeBlock"] {
        background-color: #161B22 !important;
        border-radius: 6px;
    }
    /* Allow code highlighting colors to show through */
    code { background-color: transparent !important; }

    /* 4. TABS */
    div[data-baseweb="tab"] { background-color: #161B22 !important; color: #8B949E !important; border: 1px solid #30363D; }
    div[data-baseweb="tab"][aria-selected="true"] { background-color: #1F6FEB !important; color: #FFFFFF !important; border-color: #1F6FEB; }

    /* 5. INPUTS */
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #010409 !important; color: #E0E0E0 !important; border: 1px solid #30363D; font-family: 'JetBrains Mono', monospace;
    }
    .stTextInput label, .stTextArea label, .stFileUploader label { color: #58A6FF !important; }

    /* 6. FILE UPLOADER */
    [data-testid="stFileUploaderDropzone"] { background-color: #161B22 !important; border: 1px dashed #58A6FF !important; }
    [data-testid="stFileUploaderDropzone"] div, [data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small { color: #8B949E !important; }
    [data-testid="stFileUploaderDropzone"] button { background-color: #21262D !important; color: #58A6FF !important; border: 1px solid #30363D !important; }

    /* 7. SIDEBAR */
    section[data-testid="stSidebar"] { background-color: #161B22 !important; border-right: 1px solid #30363D; }
    div[data-testid="stExpander"] { background-color: #0D1117 !important; border: 1px solid #30363D !important; }
    .streamlit-expanderHeader { background-color: #161B22 !important; color: #E6EDF3 !important; }

    /* 8. BUTTONS */
    .stButton > button { background-color: #238636 !important; color: #FFFFFF !important; border: 1px solid rgba(240, 246, 252, 0.1); }

    /* 9. TERMINAL WINDOW CSS */
    .terminal-window {
        background-color: #000000 !important;
        border: 1px solid #30363D;
        border-radius: 6px;
        padding: 15px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        height: 400px;
        overflow-y: auto;
        display: flex;
        flex-direction: column-reverse; /* Visual flow: Newest at bottom if flex-col-reverse, or top if logic inserts at 0 */
        box-shadow: inset 0 0 20px rgba(0,0,0,0.9);
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ System Control")
    with st.expander("🔑 API Credentials", expanded=True):
        current_key = os.getenv("GOOGLE_API_KEY")
        api_key_input = st.text_input("Google API Key", type="password", value=current_key if current_key else "")
        if api_key_input: os.environ["GOOGLE_API_KEY"] = api_key_input

    st.markdown("---")
    st.markdown("### 🤖 Agent Swarm")


    def status_row(color, role, model):
        c1, c2 = st.columns([1, 4])
        with c1: st.markdown(f"<span style='color:{color}'>●</span>", unsafe_allow_html=True)
        with c2: st.markdown(f"**{role}**<br><span style='font-size:0.8em; color:#8B949E'>{model}</span>",
                             unsafe_allow_html=True)


    # UPDATED: Added new agents here (Sec Ops & Test Gen)
    status_row("#A371F7", "Architect", "Gemini 2.5 Pro")
    status_row("#29B6F6", "Dep. Analyst", "Gemini 2.5 Pro")
    status_row("#58A6FF", "Developer", "Gemini 2.5 Flash")
    status_row("#D500F9", "Polisher", "Gemini 2.5 Flash")
    status_row("#FF5252", "Sec. Officer", "Gemini 2.5 Pro")  # NEW
    status_row("#69F0AE", "Test Generator", "Gemini 2.5 Flash")  # NEW
    status_row("#F0883E", "QA Engineer", "Gemini 2.5 Pro")

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #8B949E; font-size: 0.8rem;'>Java2Py Converter v4.0<br>Enterprise Edition</div>",
        unsafe_allow_html=True)

# --- MAIN CONTENT ---
col_hero_1, col_hero_2 = st.columns([3, 1])
with col_hero_1:
    st.title("Legacy Migration Engine")
    st.markdown("Transform Java Monoliths into Optimized Python Microservices.")

st.markdown("---")

# Input Section
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 1. Source Code Input")
    with st.container(border=True):
        tab_upload, tab_paste = st.tabs(["📂 File Upload", "📝 Manual Entry"])
        with tab_upload:
            uploaded_files = st.file_uploader("Select .java files", type=["java"], accept_multiple_files=True)
        with tab_paste:
            manual_code = st.text_area("Paste Java Class", height=200,
                                       placeholder="// public class PaymentService { ... }")

    st.markdown("### 2. Actions")
    start_btn = st.button("🚀 Initialize Smart Migration", use_container_width=True)

with col2:
    st.markdown("### 3. System Terminal")
    log_container = st.empty()

    # Initial State
    log_container.markdown(
        """<div class='terminal-window'>
            <div style='font-family:"JetBrains Mono", monospace; color:#58A6FF; padding:4px;'>[SYSTEM] Ready for input...</div>
        </div>""",
        unsafe_allow_html=True
    )


# --- ROBUST STREAMING LOGGER ---
class StreamlitLogger:
    def __init__(self):
        self.logs = []

    def log(self, message, level="INFO"):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")

        # Define Colors using Inline CSS
        color = "#C9D1D9"
        if level == "INFO" or level == "SYSTEM":
            color = "#58A6FF"  # Blue
        elif level == "SUCCESS":
            color = "#3FB950"  # Green
        elif level == "ERROR":
            color = "#F85149"  # Red
        elif level == "WARNING":
            color = "#D29922"  # Yellow
        elif level == "ARCHITECT":
            color = "#A371F7"  # Purple
        elif level == "QA":
            color = "#F0883E"  # Orange
        elif level == "DEP_ANALYST":
            color = "#29B6F6"  # Light Blue
        elif level == "POLISHER":
            color = "#D500F9"  # Magenta

        # UPDATED: Colors for new agents
        elif level == "SEC_OPS":
            color = "#FF5252"  # Red/Pink for Security
        elif level == "TEST_GEN":
            color = "#69F0AE"  # Teal/Green for Tests

        # CRITICAL FIX:
        # We construct the HTML string in a way that prevents indentation issues.
        entry_html = f"""
<div style='font-family: "JetBrains Mono", monospace; font-size: 13px; margin-bottom: 4px; padding: 4px 8px; background-color: rgba(255,255,255,0.05); border-left: 3px solid {color}; border-radius: 4px; display: flex; align-items: center;'>
    <span style='color: #6E7681; margin-right: 12px; font-size: 12px;'>{timestamp}</span>
    <span style='color: {color}; font-weight: bold; margin-right: 12px; min-width: 110px;'>[{level}]</span>
    <span style='color: #E6EDF3;'>{message}</span>
</div>
""".strip()

        # Insert at top
        self.logs.insert(0, entry_html)

        # Render
        full_html = "".join(self.logs)
        log_container.markdown(
            f"<div class='terminal-window'>{full_html}</div>",
            unsafe_allow_html=True
        )

        # Force UI Refresh
        time.sleep(0.02)


# --- EXECUTION LOGIC ---
if start_btn:
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("🚫 Authorization Failed: Google API Key missing.")
        st.stop()

    if not uploaded_files and not manual_code:
        st.warning("⚠️ Input Error: No source code provided.")
        st.stop()

    # Prepare Data
    java_inputs = []
    if uploaded_files:
        for up_file in uploaded_files:
            stringio = up_file.getvalue().decode("utf-8")
            java_inputs.append(JavaFile(filename=up_file.name, content=stringio))
    if manual_code:
        fname = "ManualEntry.java" if not uploaded_files else f"ManualEntry_{len(java_inputs)}.java"
        java_inputs.append(JavaFile(filename=fname, content=manual_code))

    # Initialize Logger
    logger = StreamlitLogger()
    logger.log("Session initialized. Loading content...", "INFO")


    # Async Wrapper
    async def run_process():
        return await run_conversion_pipeline(java_inputs, logger.log)


    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        py_files, plan, errors = loop.run_until_complete(run_process())

        # Display Results
        st.markdown("---")
        st.subheader("✅ Migration Results")

        # Architect Plan
        with st.expander("📄 View Architect's Strategic Plan", expanded=False):
            st.info("Graph Analysis & Strategy:")
            st.markdown(plan)

        # Generated Files
        if py_files:
            # UPDATED: Smart Tabs with Icons
            tab_names = []
            for f in py_files:
                if f.filename == "requirements.txt":
                    tab_names.append(f"📦 {f.filename}")
                elif f.filename.startswith("test_"):
                    tab_names.append(f"🧪 {f.filename}")  # Icon for Tests
                else:
                    tab_names.append(f"🐍 {f.filename}")

            tabs = st.tabs(tab_names)

            for i, tab in enumerate(tabs):
                with tab:
                    f = py_files[i]

                    # 1. Security Warnings (Top Priority)
                    if f.security_flags:
                        st.error(f"🚨 SECURITY ALERT: {f.security_flags}")
                        st.caption("The Security Officer detected potential vulnerabilities in this file.")

                    # 2. Status specific messages
                    if f.status == "error":
                        st.error(f"Syntax Error: {f.error_message}")
                    elif f.status == "polished":
                        st.success("✨ Polished (Docstrings & PEP8 Applied)")
                    elif f.status == "test":
                        st.success("✅ Unit Test Suite Generated (Pytest)")
                    elif f.filename == "requirements.txt":
                        st.info("📦 Dependency Manifest (Auto-Generated)")
                    else:
                        st.warning("⚠️ Draft Code (Polishing Skipped)")

                    # 3. Code Editor
                    st.code(f.content, language="python")  # Shows syntax highlighting

                    # 4. Download
                    st.download_button(
                        label=f"📥 Download {f.filename}",
                        data=f.content,
                        file_name=f.filename,
                        mime="text/x-python"
                    )
        else:
            logger.log("No Python files were generated. Check logs.", "ERROR")

    except Exception as e:
        logger.log(f"CRITICAL FAILURE: {str(e)}", "ERROR")
        st.error(f"System Error: {e}")