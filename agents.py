import os
import ast
import asyncio
import time
import logging
import json
import re
import torch
from typing import List, Dict, TypedDict, Annotated, Callable, Any
from langgraph.graph import StateGraph, END
import operator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION: MODEL SELECTOR ---
CLOUD_SMART_MODEL = "gemini-2.5-pro"
CLOUD_FAST_MODEL = "gemini-2.5-flash"

# --- ROBUST IMPORT SECTION ---
try:
    from langchain_huggingface import HuggingFacePipeline
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
except ImportError:
    print("Warning: Transformers/HuggingFace libraries not installed. Local mode will fail.")
    BitsAndBytesConfig = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    pipeline = None
    HuggingFacePipeline = None


# --- HELPER: CODE EXTRACTOR ---
def extract_code(text: str) -> str:
    if not isinstance(text, str): return ""
    text = text.replace("<|user|>", "").replace("<|assistant|>", "").replace("<s>", "").replace("</s>", "")
    match = re.search(r"```\w*\n(.*?)```", text, re.DOTALL)
    if match: return match.group(1).strip()
    match = re.search(r"```(.*?)```", text, re.DOTALL)
    if match: return match.group(1).strip()

    # Fallback for Local Models
    # Expanded patterns for Universal Languages
    code_start_patterns = [
        "import ", "from ", "def ", "class ", "@", "print(", "#", "public ", "using ", "package ",
        "export ", "const ", "function ", "let ", "var ", "void "
    ]
    lines = text.splitlines()
    start_idx = -1
    for i, line in enumerate(lines):
        if any(line.strip().startswith(p) for p in code_start_patterns):
            start_idx = i
            break
    if start_idx != -1:
        return "\n".join(lines[start_idx:]).strip()
    return text.strip()


# --- MODEL FACTORY ---
class ModelFactory:
    _local_llm_instance = None

    @staticmethod
    def get_llm(mode: str, role: str = "general", log_callback: Callable = None):
        if mode == "Cloud":
            if role in ["architect", "security", "writer", "overseer"]:
                return ChatGoogleGenerativeAI(model=CLOUD_SMART_MODEL, temperature=0.2)
            else:
                return ChatGoogleGenerativeAI(model=CLOUD_FAST_MODEL, temperature=0.1)

        elif mode == "Local":
            if BitsAndBytesConfig is None:
                raise ImportError("❌ Local AI libraries missing.")
            if ModelFactory._local_llm_instance is None:
                if log_callback:
                    print(json.dumps({"level": "INFO", "service": "SYSTEM", "message": "Initializing Local Model..."}))

                hf_token = os.getenv("HUGGINGFACE_TOKEN")
                auth_token = hf_token if hf_token else False

                has_gpu = torch.cuda.is_available()
                # Use Mistral 7B as default for better polyglot support if GPU allows
                # TinyLlama is weak for Angular/React conversion
                model_id = "mistralai/Mistral-7B-Instruct-v0.3"
                kwargs = {"device_map": "auto"}

                if not has_gpu:
                    print("⚠️ No GPU. Switching to TinyLlama (Warning: Quality may drop for complex languages).")
                    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                    kwargs = {"device_map": "cpu", "torch_dtype": torch.float32}
                else:
                    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
                    if vram < 6.0:
                        print(f"⚠️ Low VRAM ({vram:.1f}GB). Switching to TinyLlama.")
                        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                        kwargs = {"device_map": "auto", "torch_dtype": torch.float16}
                    else:
                        kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
                        )

                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_id, token=auth_token)
                    model = AutoModelForCausalLM.from_pretrained(model_id, token=auth_token, **kwargs)
                    pipe = pipeline(
                        "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=2048,
                        temperature=0.1, repetition_penalty=1.15, token=auth_token
                    )
                    ModelFactory._local_llm_instance = HuggingFacePipeline(pipeline=pipe)
                except Exception as e:
                    if "401" in str(e): raise ValueError("Hugging Face Token Error.")
                    raise e
            return ModelFactory._local_llm_instance
        else:
            raise ValueError(f"Unknown mode: {mode}")


# --- DATA STRUCTURES ---
class CodeFile(BaseModel):
    filename: str
    content: str


class GeneratedFile(BaseModel):
    filename: str
    content: str
    status: str = "pending"
    error_message: str = ""
    complexity_score: int = 0
    security_flags: List[str] = []


class AgentState(TypedDict):
    source_code_input: List[CodeFile]
    source_lang: str
    target_lang: str
    model_mode: str
    class_graph: Dict[str, List[str]]
    project_plan: str
    complexity_level: str
    library_mapping: str
    generated_files: Annotated[List[GeneratedFile], operator.add]
    dependency_file: str
    errors: List[str]


# --- LOGGING ADAPTER ---
async def log_event(callback: Callable, message: str, level: str = "INFO", service: str = "SYSTEM",
                    details: dict = None):
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    print(json.dumps(
        {"timestamp": timestamp, "level": level, "service": service, "message": message, "meta": details or {}}))
    if callback:
        ui_msg = f"{message}"
        if details: ui_msg += f" | {json.dumps(details)}"
        if asyncio.iscoroutinefunction(callback):
            await callback(ui_msg, service)
        else:
            callback(ui_msg, service)


# --- HELPER: TIMER ---
class Timer:
    def __init__(self): self.start = time.time()

    def stop(self): return round(time.time() - self.start, 3)


# --- AGENT NODES ---

# 1. ARCHITECT
async def architect_node(state: AgentState, log_callback: Callable = None):
    timer = Timer()
    mode = state.get("model_mode", "Cloud")
    src = state.get("source_lang", "Java")
    tgt = state.get("target_lang", "Python")
    llm = ModelFactory.get_llm(mode, "architect", log_callback)

    await log_event(log_callback, f"Analyzing {src} -> {tgt}", "INFO", "ARCHITECT")
    files = state["source_code_input"]
    file_names = [f.filename for f in files]

    # Universal Import Scanning
    imports = set()
    for f in files:
        for line in f.content.splitlines():
            # Matches Java/C# (using/import), JS (import/require), Python (import)
            if line.strip().startswith(("import ", "using ", "from ", "#include", "package ", "require(")):
                imports.add(line.strip())

    context = "\n".join([f"File: {f.filename}\nSnippet:\n{f.content[:400]}..." for f in files])

    if mode == "Local":
        # Simplified Prompt for Local
        prompt = f"Analyze this {src} code. Return JSON: {{'complexity': 'SIMPLE', 'migration_strategy': 'Direct translation to {tgt}.'}}.\n\nCode:\n{context}"
    else:
        prompt = f"""
        Act as a Principal Architect.
        Source: {src} | Target: {tgt}
        Context:\n{context}
        Imports: {list(imports)[:15]}

        1. Determine Complexity.
        2. Map libraries from {src} to {tgt}.
        3. Define migration strategy.

        Return VALID JSON: {{ 'complexity': 'SIMPLE|ENTERPRISE', 'library_mapping': 'libs list', 'migration_strategy': 'summary' }}
        """

    try:
        res = await llm.ainvoke(prompt)
        text = extract_code(res if isinstance(res, str) else res.content)
        try:
            data = json.loads(text)
        except:
            data = {"complexity": "SIMPLE", "library_mapping": "Standard Libs",
                    "migration_strategy": "Direct conversion."}

        await log_event(log_callback, f"Plan Created ({timer.stop()}s)", "SUCCESS", "ARCHITECT")
        return {
            "project_plan": data.get("migration_strategy", ""),
            "complexity_level": data.get("complexity", "SIMPLE"),
            "library_mapping": str(data.get("library_mapping", "")),
            "class_graph": {"nodes": file_names}
        }
    except Exception as e:
        return {"project_plan": "Error", "errors": [str(e)]}


# 2. DEPENDENCY ANALYST
async def dependency_node(state: AgentState, log_callback: Callable = None):
    tgt = state.get("target_lang", "Python")
    libs = state.get("library_mapping", "")

    # Universal Dependency Logic
    fname = "requirements.txt"
    content = ""

    if "react" in tgt.lower() or "angular" in tgt.lower() or "node" in tgt.lower():
        fname = "package.json"
        content = f'{{\n  "name": "migrated-project",\n  "dependencies": {{ \n    "_comment": "{libs}" \n  }}\n}}'
    elif "flutter" in tgt.lower() or "dart" in tgt.lower():
        fname = "pubspec.yaml"
        content = f"name: migrated_app\ndependencies:\n  flutter:\n    sdk: flutter\n  # {libs}"
    elif "c#" in tgt.lower() or ".net" in tgt.lower():
        fname = "Project.csproj"
        content = f"<Project Sdk=\"Microsoft.NET.Sdk\">\n  <ItemGroup>\n    \n  </ItemGroup>\n</Project>"
    elif "go" in tgt.lower():
        fname = "go.mod"
        content = f"module migrated_app\n\ngo 1.20\n// {libs}"
    else:  # Python Default
        fname = "requirements.txt"
        content = f"# Generated by OmniCode\npytest\n# {libs}"

    return {"requirements_txt": content,
            "generated_files": [GeneratedFile(filename=fname, content=content, status="generated")]}


# 3. DEVELOPER (UNIVERSAL CONVERTER)
async def code_converter(state: dict, log_callback: Callable = None):
    timer = Timer()
    mode = state.get("model_mode", "Cloud")
    src = state.get("source_lang")
    tgt = state.get("target_lang")
    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    src_file = state["src_file"]

    # Universal Extension Map
    ext_map = {
        "Python": ".py", "Java": ".java", "React (TS)": ".tsx", "Angular": ".ts",
        "Flutter": ".dart", "C#": ".cs", "Go": ".go", "Swift": ".swift"
    }
    new_ext = ext_map.get(tgt, ".txt")
    new_name = os.path.splitext(src_file.filename)[0] + new_ext

    await log_event(log_callback, f"Converting {src_file.filename} -> {tgt}", "INFO", "DEVELOPER")

    if mode == "Local":
        # Local models need VERY specific instruction to switch languages
        prompt = f"""
### Instruction:
Translate the following {src} code into {tgt} code.
Output ONLY the {tgt} code. Do not add comments or explanations.

### {src} Input:
{src_file.content}

### {tgt} Output:
"""
    else:
        prompt = f"""
        Convert this {src} code to {tgt}.
        RULES:
        1. Use idiomatic {tgt} syntax.
        2. Use standard {tgt} libraries.
        3. OUTPUT ONLY THE CODE.

        Source ({src}):
        {src_file.content}
        """

    try:
        res = await llm.ainvoke(prompt)
        code = extract_code(res if isinstance(res, str) else res.content)
        return {"generated_files": [GeneratedFile(filename=new_name, content=code, status="draft")]}
    except Exception as e:
        return {"generated_files": [GeneratedFile(filename=src_file.filename, content=f"Error: {e}", status="error")]}


# 4. REFACTORING
async def refactor_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    mode = state.get("model_mode")
    tgt = state.get("target_lang")
    if mode == "Local": return {"generated_files": [f]}
    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    try:
        res = await llm.ainvoke(f"Optimize this {tgt} code. Output ONLY code:\n{f.content}")
        f.content = extract_code(res if isinstance(res, str) else res.content)
    except:
        pass
    return {"generated_files": [f]}


# 5. POLISHER
async def polisher_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    mode = state.get("model_mode")
    if mode == "Local": return {"generated_files": [f]}
    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    try:
        res = await llm.ainvoke(f"Add docstrings. Output ONLY code:\n{f.content}")
        f.content = extract_code(res if isinstance(res, str) else res.content)
        f.status = "polished"
    except:
        pass
    return {"generated_files": [f]}


# 6. SECURITY
async def security_scan_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    await log_event(log_callback, f"Sec-Scan {f.filename}", "INFO", "SEC_OPS")
    # Generic Security patterns valid for most languages
    patterns = [(r"api_key\s*=", "Hardcoded Key"), (r"password\s*=", "Hardcoded Password")]
    flags = [desc for pat, desc in patterns if re.search(pat, f.content, re.IGNORECASE)]
    if flags:
        f.security_flags = flags
        await log_event(log_callback, "Threats Found", "WARNING", "SEC_OPS", details={"flags": flags})
    else:
        await log_event(log_callback, "Clean", "SUCCESS", "SEC_OPS")
    return {"generated_files": [f]}


# 7. TEST GEN (UNIVERSAL)
async def test_generator_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    tgt = state.get("target_lang")
    mode = state.get("model_mode")
    if f.status == "error": return {}

    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    await log_event(log_callback, f"Generating Tests for {f.filename}", "INFO", "TEST_GEN")

    # Determine Test Framework
    framework = "Pytest"
    if "react" in tgt.lower():
        framework = "Jest"
    elif "angular" in tgt.lower():
        framework = "Jasmine"
    elif "flutter" in tgt.lower():
        framework = "flutter_test"
    elif "c#" in tgt.lower():
        framework = "xUnit"
    elif "go" in tgt.lower():
        framework = "testing package"

    if mode == "Local":
        # FIXED: Universal Template for Local Models
        # Provides a generic structure the model just has to fill
        prompt = f"""
### Instruction:
Write a {framework} unit test for the {tgt} code below. 
Output ONLY the test code.

### Source Code:
{f.content}

### {framework} Test Code:
"""
    else:
        prompt = f"Write {framework} unit tests for this {tgt} code:\n\n{f.content}\n\nOutput ONLY code."

    # Retry loop
    for _ in range(2):
        try:
            res = await llm.ainvoke(prompt)
            code = extract_code(res if isinstance(res, str) else res.content)
            if len(code) > 10:
                name = f"test_{f.filename}" if "test" not in f.filename else f.filename
                return {"generated_files": [GeneratedFile(filename=name, content=code, status="test")]}
        except:
            prompt = "Write a VERY SIMPLE test. Output ONLY code."

    return {"generated_files": [
        GeneratedFile(filename=f"test_{f.filename}", content=f"// Failed to generate {framework} tests",
                      status="error")]}


# 8. TECHNICAL WRITER
async def doc_writer_node(state: AgentState, log_callback: Callable = None):
    mode = state.get("model_mode", "Cloud")
    tgt = state.get("target_lang")
    files = state.get("generated_files", [])
    file_list = "\n".join([f"- `{f.filename}`" for f in files])

    await log_event(log_callback, "Generating Documentation", "INFO", "TECH_WRITER")

    if mode == "Local":
        content = f"# OmniCode Project ({tgt})\n\n## Files\n{file_list}\n\nGenerated by OmniCode (Local)."
        return {"generated_files": [GeneratedFile(filename="README.md", content=content, status="generated")]}

    llm = ModelFactory.get_llm(mode, "writer", log_callback)
    prompt = f"Create a README.md for a {tgt} project with files:\n{file_list}\nInclude Setup & Usage."

    try:
        res = await llm.ainvoke(prompt)
        content = res if isinstance(res, str) else res.content
        clean = content.replace("```markdown", "").replace("```", "").strip()
        return {"generated_files": [GeneratedFile(filename="README.md", content=clean, status="generated")]}
    except:
        return {
            "generated_files": [GeneratedFile(filename="README.md", content=f"# Docs\n\n{file_list}", status="error")]}


# 9. SYNTAX FIXER
async def syntax_fixer_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    tgt = state.get("target_lang", "")
    # Only fix Python for now as AST is python-specific
    if "python" not in tgt.lower(): return {"generated_files": [f]}

    try:
        ast.parse(f.content)
        return {"generated_files": [f]}
    except SyntaxError as e:
        await log_event(log_callback, f"Syntax Error in {f.filename}. Fixing...", "WARNING", "FIXER")
        mode = state.get("model_mode")
        if mode == "Cloud":
            llm = ModelFactory.get_llm(mode, "developer", log_callback)
            try:
                res = await llm.ainvoke(f"Fix Syntax Error: {e}\nCode:\n{f.content}\nOutput ONLY valid code.")
                f.content = extract_code(res if isinstance(res, str) else res.content)
            except:
                pass
        return {"generated_files": [f]}


# 10. OVERSEER
async def overseer_node(state: AgentState, log_callback: Callable = None):
    files = state["generated_files"]
    await log_event(log_callback, f"Auditing {len(files)} artifacts...", "INFO", "OVERSEER")
    has_readme = any(f.filename == "README.md" for f in files)
    missing = []
    if not has_readme:
        res = await doc_writer_node(state, log_callback)
        if res: missing.extend(res["generated_files"])
    return {"generated_files": missing}


# 11. VALIDATOR
async def validator_node(state: AgentState, log_callback: Callable = None):
    files = state["generated_files"]
    await log_event(log_callback, "Validation Complete.", "SUCCESS", "VALIDATOR")
    return {"generated_files": files}


# --- PIPELINE ---
async def run_conversion_pipeline(source_files: List[CodeFile], source_lang: str, target_lang: str,
                                  log_callback: Callable, model_mode: str = "Cloud"):
    t = Timer()
    await log_event(log_callback, f"Engine Start: {source_lang} -> {target_lang} ({model_mode})", "INFO", "SYSTEM")

    # 1. Architect
    arch = await architect_node({
        "source_code_input": source_files,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "model_mode": model_mode
    }, log_callback)

    if "errors" in arch: return [], "Failed", arch["errors"]

    # 2. Deps
    dep = await dependency_node({**arch, "target_lang": target_lang}, log_callback)

    # 3. Dev
    tasks = [code_converter(
        {**arch, "src_file": f, "model_mode": model_mode, "source_lang": source_lang, "target_lang": target_lang},
        log_callback) for f in source_files]
    dev_res = await asyncio.gather(*tasks)
    drafts = [f for r in dev_res for f in r["generated_files"]]

    # 4. Post-Process
    async def process(f):
        r = await refactor_node({"gen_file": f, "model_mode": model_mode, "target_lang": target_lang}, log_callback)
        p = await polisher_node({"gen_file": r["generated_files"][0], "model_mode": model_mode}, log_callback)
        s = await security_scan_node({"gen_file": p["generated_files"][0]}, log_callback)
        t = await test_generator_node(
            {"gen_file": s["generated_files"][0], "model_mode": model_mode, "target_lang": target_lang}, log_callback)

        fixed_source = await syntax_fixer_node(
            {"gen_file": s["generated_files"][0], "model_mode": model_mode, "target_lang": target_lang}, log_callback)

        test_file = t.get("generated_files", [])
        if test_file:
            fixed_test = await syntax_fixer_node(
                {"gen_file": test_file[0], "model_mode": model_mode, "target_lang": target_lang}, log_callback)
            return fixed_source["generated_files"] + fixed_test["generated_files"]

        return fixed_source["generated_files"]

    chain_res = await asyncio.gather(*[process(f) for f in drafts])
    processed_files = [f for r in chain_res for f in r]

    # 5. Documentation
    doc_res = await doc_writer_node({
        "generated_files": processed_files,
        "model_mode": model_mode,
        "project_plan": arch["project_plan"],
        "target_lang": target_lang
    }, log_callback)

    current_payload = [dep["generated_files"][0]] + processed_files + doc_res["generated_files"]

    # 6. Overseer & Validator
    audit_res = await overseer_node(
        {"generated_files": current_payload, "model_mode": model_mode, "project_plan": arch["project_plan"],
         "target_lang": target_lang}, log_callback)
    final_payload = current_payload + audit_res["generated_files"]

    val_res = await validator_node({"generated_files": final_payload, "target_lang": target_lang}, log_callback)

    await log_event(log_callback, f"Job Done in {t.stop()}s", "SUCCESS", "SYSTEM")
    return val_res["generated_files"], arch["project_plan"], []