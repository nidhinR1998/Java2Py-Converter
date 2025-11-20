import streamlit as st
import logging

# --- 1. SILENCE DOTENV WARNINGS ---
logging.getLogger("dotenv").setLevel(logging.CRITICAL)

import asyncio
import os
import json
import time
import datetime
import requests
from dotenv import load_dotenv
from agents import run_conversion_pipeline, JavaFile
from streamlit_lottie import st_lottie

load_dotenv(override=True)

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Java2Py Enterprise Architect",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded"
)


# --- ASSETS ---
def load_lottie_url(url: str):
    try:
        r = requests.get(url, timeout=2)
        if r.status_code != 200: return None
        return r.json()
    except:
        return None


if "animations" not in st.session_state:
    st.session_state.animations = {
        "coding": load_lottie_url("https://lottie.host/5a806148-8964-447f-a4f0-4938900692d7/q5Q7g7k1wH.json"),
        "scanning": load_lottie_url("https://lottie.host/3f203469-6c48-409a-b54b-65491495461f/49t6E6w7eB.json"),
        "success": load_lottie_url("https://lottie.host/63d44702-7206-45ee-897d-864f5914d50e/G6k7K7x8iI.json")
    }

# --- SESSION STATE ---
if "logs" not in st.session_state: st.session_state.logs = []
if "results" not in st.session_state: st.session_state.results = None
if "is_running" not in st.session_state: st.session_state.is_running = False

# --- CSS THEME ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=JetBrains+Mono:wght@400;700&display=swap');
    .stApp { background-color: #0E1117 !important; font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4, h5, h6, p, li, span, div, label { color: #C9D1D9 !important; }
    .stCodeBlock, pre, div[data-testid="stCodeBlock"] { background-color: #161B22 !important; border-radius: 6px; }
    code { background-color: transparent !important; }
    div[data-baseweb="tab"] { background-color: #161B22 !important; color: #8B949E !important; border: 1px solid #30363D; }
    div[data-baseweb="tab"][aria-selected="true"] { background-color: #1F6FEB !important; color: #FFFFFF !important; border-color: #1F6FEB; }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea { background-color: #010409 !important; color: #E0E0E0 !important; border: 1px solid #30363D; font-family: 'JetBrains Mono', monospace; }
    .stTextInput label, .stTextArea label, .stFileUploader label { color: #58A6FF !important; }
    [data-testid="stFileUploaderDropzone"] { background-color: #161B22 !important; border: 1px dashed #58A6FF !important; }
    [data-testid="stFileUploaderDropzone"] div, [data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small { color: #8B949E !important; }
    [data-testid="stFileUploaderDropzone"] button { background-color: #21262D !important; color: #58A6FF !important; border: 1px solid #30363D !important; }
    section[data-testid="stSidebar"] { background-color: #161B22 !important; border-right: 1px solid #30363D; }
    div[data-testid="stExpander"] { background-color: #0D1117 !important; border: 1px solid #30363D !important; }
    .streamlit-expanderHeader { background-color: #161B22 !important; color: #E6EDF3 !important; }
    .stButton > button { background-color: #238636 !important; color: #FFFFFF !important; border: 1px solid rgba(240, 246, 252, 0.1); }
    .terminal-window { background-color: #000000 !important; border: 1px solid #30363D; border-radius: 6px; padding: 15px; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; height: 450px; overflow-y: auto; display: flex; flex-direction: column-reverse; box-shadow: inset 0 0 20px rgba(0,0,0,0.9); }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ System Control")
    ui_disabled = st.session_state.is_running

    model_mode = st.radio(
        "Compute Engine",
        ["Cloud (Google Gemini)", "Local (Hugging Face)"],
        index=0,
        disabled=ui_disabled,
        help="Cloud uses paid/API keys. Local uses offline models (Requires GPU)."
    )
    selected_mode = "Cloud" if "Cloud" in model_mode else "Local"

    with st.expander("🔑 API Credentials", expanded=(selected_mode == "Cloud")):
        current_key = os.getenv("GOOGLE_API_KEY")
        api_key_input = st.text_input("Google API Key", type="password", value=current_key if current_key else "",
                                      disabled=ui_disabled)
        if api_key_input: os.environ["GOOGLE_API_KEY"] = api_key_input
        if selected_mode == "Local":
            st.info("Note: Local mode ignores Google API Key.")

    st.markdown("---")
    st.markdown("### 🤖 Active Agents")


    def status_row(color, role, model):
        c1, c2 = st.columns([1, 4])
        with c1: st.markdown(f"<span style='color:{color}'>●</span>", unsafe_allow_html=True)
        with c2: st.markdown(f"**{role}**<br><span style='font-size:0.8em; color:#8B949E'>{model}</span>",
                             unsafe_allow_html=True)


    active_model = "Gemini 2.5" if selected_mode == "Cloud" else "Mistral 7B"
    status_row("#A371F7", "Architect", active_model)
    status_row("#29B6F6", "Dep. Analyst", active_model)
    status_row("#58A6FF", "Developer", active_model)
    status_row("#00E5FF", "Refactoring Spec.", active_model)
    status_row("#D500F9", "Polisher", active_model)
    status_row("#FF5252", "Sec. Officer", "Heuristic Engine")
    status_row("#69F0AE", "Test Generator", active_model)
    status_row("#FF9100", "Tech Writer", active_model)
    status_row("#F0883E", "QA Engineer", active_model)

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #8B949E; font-size: 0.8rem;'>Java2Py Converter v6.2<br>Enterprise Edition</div>",
        unsafe_allow_html=True)

# --- MAIN CONTENT ---
col_hero_1, col_hero_2 = st.columns([3, 1])
with col_hero_1:
    st.title("Legacy Migration Engine")
    st.markdown(
        f"Transform Java Monoliths into Optimized Python Microservices.<br><span style='color:#58A6FF'>Running on: {selected_mode} Infrastructure</span>",
        unsafe_allow_html=True)

st.markdown("---")

col1, col2 = st.columns([1.2, 1], gap="large")

with col1:
    st.markdown("### 1. Source Code Input")
    with st.container(border=True):
        tab_upload, tab_paste = st.tabs(["📂 File Upload", "📝 Manual Entry"])
        with tab_upload:
            uploaded_files = st.file_uploader("Select .java files", type=["java"], accept_multiple_files=True,
                                              disabled=ui_disabled)
        with tab_paste:
            manual_code = st.text_area("Paste Java Class", height=200,
                                       placeholder="// public class PaymentService { ... }", disabled=ui_disabled)

    st.markdown("### 2. Actions")


    def start_processing():
        st.session_state.is_running = True
        st.session_state.logs = []
        st.session_state.results = None


    if not st.session_state.is_running:
        st.button("🚀 Initialize Smart Migration", use_container_width=True, on_click=start_processing)
    else:
        st.button("⏳ Processing... (UI Locked)", use_container_width=True, disabled=True)

    if st.session_state.is_running:
        anim_data = st.session_state.animations.get("scanning")
        if anim_data:
            st_lottie(anim_data, height=200, key="scanning")
        else:
            st.spinner("Agents working...")
    elif st.session_state.results:
        anim_data = st.session_state.animations.get("success")
        if anim_data: st_lottie(anim_data, height=150, key="success")

with col2:
    st.markdown("### 3. System Terminal")
    log_container = st.empty()
    full_html = "".join(st.session_state.logs)
    if full_html:
        log_container.markdown(f"<div class='terminal-window'>{full_html}</div>", unsafe_allow_html=True)
    else:
        log_container.markdown(
            """<div class='terminal-window'>
                <div style='font-family:"JetBrains Mono", monospace; color:#58A6FF; padding:4px;'>[SYSTEM] Ready for input...</div>
            </div>""",
            unsafe_allow_html=True
        )


# --- LOGGING CLASS ---
class StreamlitLogger:
    def __init__(self):
        pass

    def log(self, message, level="INFO"):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        color = "#C9D1D9"
        if level == "INFO" or level == "SYSTEM":
            color = "#58A6FF"
        elif level == "SUCCESS":
            color = "#3FB950"
        elif level == "ERROR":
            color = "#F85149"
        elif level == "WARNING":
            color = "#D29922"
        elif level == "ARCHITECT":
            color = "#A371F7"
        elif level == "QA":
            color = "#F0883E"
        elif level == "DEP_ANALYST":
            color = "#29B6F6"
        elif level == "POLISHER":
            color = "#D500F9"
        elif level == "SEC_OPS":
            color = "#FF5252"
        elif level == "TEST_GEN":
            color = "#69F0AE"
        elif level == "TECH_WRITER":
            color = "#FF9100"
        elif level == "REFACTOR":
            color = "#00E5FF"

        entry_html = f"""
<div style='font-family: "JetBrains Mono", monospace; font-size: 13px; margin-bottom: 4px; padding: 4px 8px; background-color: rgba(255,255,255,0.05); border-left: 3px solid {color}; border-radius: 4px; display: flex; align-items: center;'>
    <span style='color: #6E7681; margin-right: 12px; font-size: 12px;'>{timestamp}</span>
    <span style='color: {color}; font-weight: bold; margin-right: 12px; min-width: 100px;'>[{level}]</span>
    <span style='color: #E6EDF3;'>{message}</span>
</div>
""".strip()
        st.session_state.logs.insert(0, entry_html)
        full_html = "".join(st.session_state.logs)
        log_container.markdown(f"<div class='terminal-window'>{full_html}</div>", unsafe_allow_html=True)
        time.sleep(0.02)


# --- EXECUTION LOGIC ---
if st.session_state.is_running and not st.session_state.results:
    if selected_mode == "Cloud" and not os.getenv("GOOGLE_API_KEY"):
        st.error("🚫 Cloud Mode requires Google API Key.")
        st.session_state.is_running = False
        st.rerun()

    if not uploaded_files and not manual_code:
        st.warning("⚠️ Input Error: No source code provided.")
        st.session_state.is_running = False
        st.rerun()

    java_inputs = []
    if uploaded_files:
        for up_file in uploaded_files:
            stringio = up_file.getvalue().decode("utf-8")
            java_inputs.append(JavaFile(filename=up_file.name, content=stringio))
    if manual_code:
        fname = "ManualEntry.java" if not uploaded_files else f"ManualEntry_{len(java_inputs)}.java"
        java_inputs.append(JavaFile(filename=fname, content=manual_code))

    logger = StreamlitLogger()
    logger.log(f"Session initialized. Mode: {selected_mode}", "INFO")


    async def run_process():
        return await run_conversion_pipeline(java_inputs, logger.log, model_mode=selected_mode)


    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        py_files, plan, errors = loop.run_until_complete(run_process())
        st.session_state.results = {"py_files": py_files, "plan": plan}

    except Exception as e:
        logger.log(f"CRITICAL FAILURE: {str(e)}", "ERROR")
        st.error(f"System Error: {e}")

    finally:
        st.session_state.is_running = False
        st.rerun()

# --- DISPLAY RESULTS ---
if st.session_state.results:
    py_files = st.session_state.results["py_files"]
    plan = st.session_state.results["plan"]

    st.markdown("---")
    st.subheader("✅ Migration Results")

    with st.expander("📄 View Architect's Strategic Plan", expanded=False):
        st.info("Graph Analysis & Strategy:")
        st.markdown(plan)

    if py_files:
        # --- UPDATED TAB LOGIC FOR README ---
        tab_names = []
        for f in py_files:
            if f.filename == "requirements.txt":
                tab_names.append(f"📦 {f.filename}")
            elif f.filename == "README.md":
                tab_names.append(f"📖 README")  # Explicit Icon
            elif f.filename.startswith("test_"):
                tab_names.append(f"🧪 {f.filename}")
            else:
                tab_names.append(f"🐍 {f.filename}")

        tabs = st.tabs(tab_names)

        for i, tab in enumerate(tabs):
            with tab:
                f = py_files[i]
                if f.security_flags:
                    st.error(f"🚨 SECURITY ALERT: Vulnerabilities Detected")
                    for flag in f.security_flags: st.caption(f"⚠️ {flag}")

                # RENDER README AS MARKDOWN
                if f.filename == "README.md":
                    st.success("📖 Documentation Generated by Technical Writer Agent")
                    st.markdown(f.content)  # Renders rich text
                elif f.filename == "requirements.txt":
                    st.info("📦 Dependency Manifest")
                    st.code(f.content, language="text")
                elif f.status == "error":
                    st.error(f"Syntax Error: {f.error_message}")
                    st.code(f.content, language="python")
                elif f.status == "polished":
                    st.success("✨ Refactored & Polished")
                    st.code(f.content, language="python")
                else:
                    st.warning("⚠️ Draft Code")
                    st.code(f.content, language="python")

                st.download_button(label=f"📥 Download {f.filename}", data=f.content, file_name=f.filename,
                                   mime="text/x-python")