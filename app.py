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
from agents import run_conversion_pipeline, CodeFile
from streamlit_lottie import st_lottie

load_dotenv(override=True)

# --- CONFIGURATION ---
st.set_page_config(
    page_title="OmniCode Universal Converter",
    layout="wide",
    page_icon="🌐",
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

# --- ENTERPRISE DARK CSS THEME (DROPDOWN FIX INCLUDED) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=JetBrains+Mono:wght@400;700&display=swap');

    /* 1. MAIN BACKGROUNDS */
    .stApp { background-color: #0E1117 !important; font-family: 'Inter', sans-serif; }
    section[data-testid="stSidebar"] { background-color: #161B22 !important; border-right: 1px solid #30363D; }

    /* 2. TEXT & HEADERS */
    h1, h2, h3, h4, h5, h6, p, li, span, div, label { color: #C9D1D9 !important; }

    /* 3. INPUT FIELDS */
    .stTextInput > div > div > input, 
    .stTextArea > div > div > textarea { 
        background-color: #010409 !important; 
        color: #E0E0E0 !important; 
        border: 1px solid #30363D; 
        font-family: 'JetBrains Mono', monospace; 
    }

    /* 4. DROPDOWN FIXES */
    div[data-baseweb="select"] > div { background-color: #010409 !important; border: 1px solid #30363D !important; }
    div[data-baseweb="select"] * { color: #E0E0E0 !important; }
    ul[data-baseweb="menu"] { background-color: #161B22 !important; border: 1px solid #30363D !important; }
    li[data-baseweb="option"] { background-color: #161B22 !important; color: #C9D1D9 !important; }
    li[data-baseweb="option"]:hover, li[aria-selected="true"] { background-color: #1F6FEB !important; }
    div[data-baseweb="select"] svg { fill: #58A6FF !important; }

    .stTextInput label, .stTextArea label, .stFileUploader label, .stSelectbox label { color: #58A6FF !important; }

    /* 5. FILE UPLOADER */
    [data-testid="stFileUploaderDropzone"] { background-color: #161B22 !important; border: 1px dashed #58A6FF !important; }
    [data-testid="stFileUploaderDropzone"] div, [data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small { color: #8B949E !important; }
    [data-testid="stFileUploaderDropzone"] button { background-color: #21262D !important; color: #58A6FF !important; border: 1px solid #30363D !important; }

    /* 6. BUTTONS */
    .stButton > button { background-color: #238636 !important; color: #FFFFFF !important; border: 1px solid rgba(240, 246, 252, 0.1); }
    .stButton > button:hover { background-color: #2ea043 !important; border-color: #8b949e !important; }

    /* 7. TABS */
    div[data-baseweb="tab"] { background-color: #161B22 !important; color: #8B949E !important; border: 1px solid #30363D; }
    div[data-baseweb="tab"][aria-selected="true"] { background-color: #1F6FEB !important; color: #FFFFFF !important; border-color: #1F6FEB; }

    /* 8. CODE BLOCKS */
    .stCodeBlock, pre, div[data-testid="stCodeBlock"] { background-color: #161B22 !important; border-radius: 6px; border: 1px solid #30363D; }
    code { background-color: transparent !important; }

    /* 9. EXPANDERS */
    div[data-testid="stExpander"] { background-color: #0D1117 !important; border: 1px solid #30363D !important; }
    .streamlit-expanderHeader { background-color: #161B22 !important; color: #E6EDF3 !important; }

    /* 10. TERMINAL WINDOW */
    .terminal-window { 
        background-color: #000000 !important; 
        border: 1px solid #30363D; 
        border-radius: 6px; 
        padding: 15px; 
        font-family: 'JetBrains Mono', monospace; 
        font-size: 0.85rem; 
        height: 450px; 
        overflow-y: auto; 
        display: flex; 
        flex-direction: column-reverse; 
        box-shadow: inset 0 0 20px rgba(0,0,0,0.9); 
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ Engine Control")
    ui_disabled = st.session_state.is_running

    model_mode = st.radio(
        "Compute Engine",
        ["Cloud (Google Gemini)", "Local (Hugging Face)"],
        index=0, disabled=ui_disabled,
        help="Cloud uses paid/API keys. Local uses offline models (Requires GPU)."
    )
    selected_mode = "Cloud" if "Cloud" in model_mode else "Local"

    with st.expander("🔑 Credentials", expanded=(selected_mode == "Cloud")):
        api_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY") or "",
                                disabled=ui_disabled)
        if api_key: os.environ["GOOGLE_API_KEY"] = api_key

    st.markdown("---")
    st.markdown("### 🌐 Translation Mode")

    src_lang = st.selectbox("Source Language",
                            ["Java", "Python", "JavaScript", "TypeScript", "C# (.NET)", "Dart (Flutter)", "Go",
                             "Kotlin", "Swift"],
                            index=0, disabled=ui_disabled)

    tgt_lang = st.selectbox("Target Language",
                            ["Python", "Java", "React (TS)", "Angular", "Flutter", "C#", "Go", "Rust"],
                            index=0, disabled=ui_disabled)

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
    status_row("#FFD600", "The Overseer", "Pipeline Auditor")  # NEW
    status_row("#7C4DFF", "The Validator", "Deep Analysis")  # NEW

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #8B949E; font-size: 0.8rem;'>OmniCode Converter v8.0<br>Enterprise Edition</div>",
        unsafe_allow_html=True)

# --- MAIN CONTENT ---
col_hero_1, col_hero_2 = st.columns([3, 1])
with col_hero_1:
    st.title("OmniCode Universal Converter")
    st.markdown(
        f"Transform **{src_lang}** Monoliths into **{tgt_lang}** Microservices.<br><span style='color:#58A6FF'>Engine: {selected_mode}</span>",
        unsafe_allow_html=True)

st.markdown("---")

col1, col2 = st.columns([1.2, 1], gap="large")

with col1:
    st.markdown("### 1. Input Code")
    with st.container(border=True):
        tab_upload, tab_paste = st.tabs(["📂 File Upload", "📝 Manual Entry"])
        with tab_upload:
            uploaded_files = st.file_uploader(f"Select {src_lang} files", accept_multiple_files=True,
                                              disabled=ui_disabled)
        with tab_paste:
            manual_code = st.text_area("Paste Code Snippet", height=200,
                                       placeholder=f"// Paste {src_lang} code here...", disabled=ui_disabled)

    st.markdown("### 2. Orchestration")


    def start_processing():
        st.session_state.is_running = True
        st.session_state.logs = []
        st.session_state.results = None


    if not st.session_state.is_running:
        st.button(f"🚀 Translate to {tgt_lang}", use_container_width=True, on_click=start_processing)
    else:
        st.button("⏳ Translating... (UI Locked)", use_container_width=True, disabled=True)

    if st.session_state.is_running:
        anim = st.session_state.animations.get("scanning")
        if anim:
            st_lottie(anim, height=200, key="scan")
        else:
            st.spinner("Processing...")
    elif st.session_state.results:
        anim = st.session_state.animations.get("success")
        if anim: st_lottie(anim, height=150, key="success")

with col2:
    st.markdown("### 3. Live Terminal")
    log_container = st.empty()

    full_html = "".join(st.session_state.logs)
    if full_html:
        log_container.markdown(f"<div class='terminal-window'>{full_html}</div>", unsafe_allow_html=True)
    else:
        log_container.markdown(
            """<div class='terminal-window'>
                <div style='font-family:"JetBrains Mono", monospace; color:#58A6FF; padding:4px;'>[SYSTEM] Ready...</div>
            </div>""",
            unsafe_allow_html=True
        )


# --- LOGGER ---
class StreamlitLogger:
    def __init__(self):
        pass

    def log(self, message, level="INFO"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        color = "#58A6FF"
        if "SUCCESS" in level:
            color = "#3FB950"
        elif "ERROR" in level:
            color = "#F85149"
        elif "WARNING" in level:
            color = "#D29922"
        elif "ARCHITECT" in level:
            color = "#A371F7"
        elif "SEC" in level:
            color = "#FF5252"
        elif "TECH" in level:
            color = "#FF9100"
        elif "OVERSEER" in level:
            color = "#FFD600"  # Gold
        elif "VALIDATOR" in level:
            color = "#7C4DFF"  # Deep Purple

        html = f"<div style='margin-bottom:4px; padding:4px 8px; background:rgba(255,255,255,0.05); border-left:3px solid {color}; border-radius:4px; display:flex;'><span style='color:#6E7681; margin-right:10px;'>{ts}</span><span style='color:{color}; font-weight:bold; min-width:100px;'>[{level}]</span><span style='color:#E6EDF3'>{message}</span></div>"
        st.session_state.logs.insert(0, html)
        full_html = "".join(st.session_state.logs)
        log_container.markdown(f"<div class='terminal-window'>{full_html}</div>", unsafe_allow_html=True)
        time.sleep(0.02)


# --- EXECUTION ---
if st.session_state.is_running and not st.session_state.results:
    if selected_mode == "Cloud" and not os.getenv("GOOGLE_API_KEY"):
        st.error("API Key missing")
        st.session_state.is_running = False
        st.rerun()

    if not uploaded_files and not manual_code:
        st.warning("No input provided")
        st.session_state.is_running = False
        st.rerun()

    inputs = []
    if uploaded_files:
        for f in uploaded_files:
            inputs.append(CodeFile(filename=f.name, content=f.getvalue().decode("utf-8", errors="ignore")))
    if manual_code:
        # Extension guessing
        ext_map = {"Java": ".java", "Python": ".py", "JavaScript": ".js", "TypeScript": ".ts", "C#": ".cs",
                   "Dart": ".dart", "Go": ".go"}
        ext = ext_map.get(src_lang, ".txt")
        inputs.append(CodeFile(filename=f"ManualSnippet{ext}", content=manual_code))

    logger = StreamlitLogger()
    logger.log(f"Job Started: {src_lang} -> {tgt_lang}", "INFO")


    async def run():
        return await run_conversion_pipeline(inputs, src_lang, tgt_lang, logger.log, selected_mode)


    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        files, plan, errs = loop.run_until_complete(run())
        st.session_state.results = {"files": files, "plan": plan}
    except Exception as e:
        logger.log(f"FATAL: {str(e)}", "ERROR")
        st.error(e)
    finally:
        st.session_state.is_running = False
        st.rerun()

# --- RESULTS ---
if st.session_state.results:
    files = st.session_state.results["files"]
    plan = st.session_state.results["plan"]

    st.markdown("---")
    st.subheader("✅ Generated Artifacts")
    with st.expander("🗺️ Migration Blueprint", expanded=False):
        st.markdown(plan)

    if files:
        tabs = st.tabs([f"📄 {f.filename}" for f in files])
        for i, tab in enumerate(tabs):
            with tab:
                f = files[i]
                if f.security_flags: st.error(f"Security Alert: {f.security_flags}")

                # Smart Syntax Highlighting
                lang_map = {"py": "python", "java": "java", "js": "javascript", "ts": "typescript", "dart": "dart",
                            "cs": "csharp", "json": "json", "md": "markdown", "yaml": "yaml"}
                ext = f.filename.split(".")[-1]
                code_lang = lang_map.get(ext, "text")

                if f.filename == "README.md":
                    st.markdown(f.content)
                else:
                    st.code(f.content, language=code_lang)

                st.download_button(f"Download {f.filename}", f.content, file_name=f.filename)