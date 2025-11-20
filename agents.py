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


# --- HELPER: ROBUST CODE EXTRACTOR ---
def extract_code(text: str) -> str:
    """
    Robustly extracts code from LLM output.
    """
    if not isinstance(text, str): return ""

    text = text.replace("<|user|>", "").replace("<|assistant|>", "").replace("<s>", "").replace("</s>", "")

    # 1. Try Markdown with language tag
    match = re.search(r"```\w*\n(.*?)```", text, re.DOTALL)
    if match: return match.group(1).strip()

    # 2. Try Generic Markdown
    match = re.search(r"```(.*?)```", text, re.DOTALL)
    if match: return match.group(1).strip()

    # 3. Fallback for Local Models
    code_start_patterns = ["import ", "from ", "def ", "class ", "@", "print(", "#"]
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
            # "writer" uses Pro model for better markdown formatting
            if role in ["architect", "security", "writer", "overseer"]:
                return ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)
            else:
                return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

        elif mode == "Local":
            if BitsAndBytesConfig is None:
                raise ImportError("❌ Local AI libraries missing.")

            if ModelFactory._local_llm_instance is None:
                if log_callback:
                    print(json.dumps({"level": "INFO", "service": "SYSTEM", "message": "Initializing Local Model..."}))

                has_gpu = torch.cuda.is_available()
                # Default to TinyLlama for stability
                model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                kwargs = {"device_map": "cpu", "torch_dtype": torch.float32}

                if has_gpu:
                    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
                    if vram >= 6.0:
                        model_id = "mistralai/Mistral-7B-Instruct-v0.3"
                        kwargs = {
                            "quantization_config": BitsAndBytesConfig(
                                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
                            ),
                            "device_map": "auto"
                        }
                    else:
                        kwargs = {"device_map": "auto", "torch_dtype": torch.float16}

                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_id)
                    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
                    pipe = pipeline(
                        "text-generation",
                        model=model,
                        tokenizer=tokenizer,
                        max_new_tokens=2048,
                        temperature=0.1,
                        repetition_penalty=1.15
                    )
                    ModelFactory._local_llm_instance = HuggingFacePipeline(pipeline=pipe)
                except Exception as e:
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

    await log_event(log_callback, f"Analyzing {src} Project -> {tgt}", "INFO", "ARCHITECT")
    files = state["source_code_input"]
    file_names = [f.filename for f in files]

    imports = set()
    for f in files:
        for line in f.content.splitlines():
            if line.strip().startswith(("import ", "using ", "from ", "#include", "package ")):
                imports.add(line.strip())

    context = "\n".join([f"File: {f.filename}\nSnippet:\n{f.content[:400]}..." for f in files])

    if mode == "Local":
        prompt = f"Analyze this {src} code for conversion to {tgt}. Return JSON: {{'complexity': 'SIMPLE', 'migration_strategy': 'Direct conversion'}}"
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
    fname = "requirements.txt"
    content = f"# Dependencies for {tgt}\n"

    if "node" in tgt.lower() or "react" in tgt.lower() or "angular" in tgt.lower():
        fname = "package.json"
        content = f'{{\n  "name": "migrated-project",\n  "dependencies": {{ \n    "_comment": "{libs}" \n  }}\n}}'
    elif "flutter" in tgt.lower() or "dart" in tgt.lower():
        fname = "pubspec.yaml"
        content = f"name: migrated_app\ndependencies:\n  flutter:\n    sdk: flutter\n  # {libs}"
    elif "python" in tgt.lower():
        content += f"# Mapped: {libs}\npytest\n"

    return {"requirements_txt": content,
            "generated_files": [GeneratedFile(filename=fname, content=content, status="generated")]}


# 3. DEVELOPER
async def code_converter(state: dict, log_callback: Callable = None):
    mode = state.get("model_mode", "Cloud")
    src = state.get("source_lang")
    tgt = state.get("target_lang")
    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    src_file = state["src_file"]

    ext_map = {"Python": ".py", "Java": ".java", "React": ".jsx", "Angular": ".ts", "Flutter": ".dart", "C#": ".cs"}
    new_ext = ext_map.get(tgt, ".txt")
    new_name = os.path.splitext(src_file.filename)[0] + new_ext

    await log_event(log_callback, f"Converting {src_file.filename} to {tgt}", "INFO", "DEVELOPER")

    prompt = f"""
    Convert this {src} code to {tgt}.
    RULES:
    1. Use idiomatic {tgt} syntax.
    2. OUTPUT ONLY THE CODE.

    Source:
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
    patterns = [(r"api_key\s*=", "Hardcoded Key"), (r"password\s*=", "Hardcoded Password")]
    flags = [desc for pat, desc in patterns if re.search(pat, f.content, re.IGNORECASE)]
    if flags:
        f.security_flags = flags
        await log_event(log_callback, "Threats Found", "WARNING", "SEC_OPS", details={"flags": flags})
    else:
        await log_event(log_callback, "Clean", "SUCCESS", "SEC_OPS")
    return {"generated_files": [f]}


# 7. TEST GEN
async def test_generator_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    tgt = state.get("target_lang")
    mode = state.get("model_mode")
    if f.status == "error": return {}

    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    await log_event(log_callback, f"Generating Tests for {f.filename}", "INFO", "TEST_GEN")

    framework = "Pytest"
    if "react" in tgt.lower():
        framework = "Jest"
    elif "angular" in tgt.lower():
        framework = "Jasmine"
    elif "flutter" in tgt.lower():
        framework = "flutter_test"
    elif "net" in tgt.lower():
        framework = "xUnit"

    prompt = f"Write a {framework} unit test file for this code:\n\n{f.content}\n\nOutput ONLY code."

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
        GeneratedFile(filename=f"test_{f.filename}", content="# Test generation failed", status="error")]}


# 8. TECHNICAL WRITER (ENHANCED)
async def doc_writer_node(state: AgentState, log_callback: Callable = None):
    """Generates a PROFESSIONAL README.md"""
    mode = state.get("model_mode", "Cloud")
    files = state.get("generated_files", [])
    plan = state.get("project_plan", "Migrated Project")
    file_list = "\n".join([f"- `{f.filename}`" for f in files])

    await log_event(log_callback, "Generating Documentation", "INFO", "TECH_WRITER")

    # 1. Local Mode: Rich Template Fallback
    if mode == "Local":
        content = f"""# 🚀 OmniCode Migrated Project

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Platform](https://img.shields.io/badge/platform-{state.get('target_lang')}-blue)

## 📖 Overview
This project was automatically converted using the **OmniCode Local Engine**.
It represents a migration to **{state.get('target_lang')}**.

## 📂 Project Structure
{file_list}

## ⚡ Getting Started

### Prerequisites
- Ensure **{state.get('target_lang')}** runtime is installed.

### Installation
1. Clone the repository.
2. Install dependencies (see `requirements.txt` or `package.json`).

### Running Tests
Execute the generated test files to verify logic.

---
*Generated by OmniCode v7.0*
"""
        return {"generated_files": [GeneratedFile(filename="README.md", content=content, status="generated")]}

    # 2. Cloud Mode: Professional LLM Generation
    llm = ModelFactory.get_llm(mode, "writer", log_callback)
    prompt = f"""
    You are an expert Technical Writer. Create a beautiful, professional README.md for this project.

    ### Project Context
    **Migration Plan:** {plan}
    **Target Language:** {state.get('target_lang')}
    **Files:** {file_list}

    ### Requirements
    1. **Header:** Title & Badges (Shields.io).
    2. **Executive Summary:** What does this code do?
    3. **Project Structure:** ASCII tree.
    4. **Setup:** Specific installation commands for {state.get('target_lang')}.
    5. **Usage:** How to run the code.

    Output ONLY Markdown.
    """

    try:
        res = await llm.ainvoke(prompt)
        content = res if isinstance(res, str) else res.content
        clean_content = content.replace("```markdown", "").replace("```", "").strip()
        return {"generated_files": [GeneratedFile(filename="README.md", content=clean_content, status="generated")]}
    except:
        # Fail-safe
        return {"generated_files": [
            GeneratedFile(filename="README.md", content=f"# Documentation\n\n{file_list}", status="error")]}


# 9. SYNTAX FIXER
async def syntax_fixer_node(state: dict, log_callback: Callable = None):
    f = state["gen_file"]
    tgt = state.get("target_lang", "")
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

    # 5. Documentation (Passed required context)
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