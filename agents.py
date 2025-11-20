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
            if role == "architect" or role == "security" or role == "writer":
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
                        max_new_tokens=1024,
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
class JavaFile(BaseModel):
    filename: str
    content: str


class PythonFile(BaseModel):
    filename: str
    content: str
    status: str = "pending"
    error_message: str = ""
    complexity_score: int = 0
    security_flags: List[str] = []


class AgentState(TypedDict):
    java_code_input: List[JavaFile]
    model_mode: str
    class_graph: Dict[str, List[str]]
    project_plan: str
    complexity_level: str
    library_mapping: str
    python_files: Annotated[List[PythonFile], operator.add]
    requirements_txt: str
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
    llm = ModelFactory.get_llm(mode, "architect", log_callback)

    await log_event(log_callback, f"Analyzing Structure ({mode})", "INFO", "ARCHITECT")

    java_files = state["java_code_input"]
    class_names = [f.filename.replace(".java", "") for f in java_files]
    dependency_graph = {}
    imports = set()

    for jf in java_files:
        current = jf.filename.replace(".java", "")
        dependency_graph[current] = [o for o in class_names if o != current and o in jf.content]
        for line in jf.content.splitlines():
            if line.strip().startswith("import "): imports.add(line.strip())

    context = "\n".join([f"File: {f.filename}\nCode Snippet:\n{f.content[:300]}..." for f in java_files])

    if mode == "Local":
        prompt_text = f"Analyze this code. Return JSON: {{'complexity': 'SIMPLE', 'migration_strategy': 'Direct conversion'}}.\n\nCode:\n{context}"
    else:
        prompt_text = f"Act as Architect. Analyze context:\n{context}\nImports: {list(imports)[:10]}\nReturn JSON: {{ 'complexity': 'SIMPLE|ENTERPRISE', 'python_libraries': [], 'migration_strategy': 'summary' }}"

    try:
        res = await llm.ainvoke(prompt_text)
        text = extract_code(res if isinstance(res, str) else res.content)
        try:
            data = json.loads(text)
        except:
            data = {"complexity": "SIMPLE", "python_libraries": [], "migration_strategy": "Strategy generated."}

        await log_event(log_callback, f"Plan Created ({timer.stop()}s)", "SUCCESS", "ARCHITECT")
        return {
            "project_plan": data.get("migration_strategy", ""),
            "complexity_level": data.get("complexity", "SIMPLE"),
            "library_mapping": ", ".join(data.get("python_libraries", [])),
            "class_graph": dependency_graph
        }
    except Exception as e:
        return {"project_plan": "Error", "errors": [str(e)]}


# 2. DEPENDENCY
async def dependency_node(state: AgentState, log_callback: Callable = None):
    libs = state.get("library_mapping", "")
    reqs = f"# Generated by Java2Py\npytest\n" + libs.replace(",", "\n")
    return {"requirements_txt": reqs,
            "python_files": [PythonFile(filename="requirements.txt", content=reqs, status="generated")]}


# 3. DEVELOPER
async def code_converter(state: dict, log_callback: Callable = None):
    timer = Timer()
    mode = state.get("model_mode", "Cloud")
    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    java_file = state["java_file"]

    await log_event(log_callback, f"Converting {java_file.filename}", "INFO", "DEVELOPER")

    if mode == "Local":
        prompt = f"""
### Instruction:
Translate this Java code into Python. Use standard Python libraries. Do not add comments. Output only the Python code.

### Java Input:
{java_file.content}

### Python Output:
"""
    else:
        prompt = f"""
        Convert this Java code to Python.
        RULES:
        1. Use snake_case.
        2. Convert Types (Map->dict).
        3. OUTPUT ONLY PYTHON CODE.

        Java Code:
        {java_file.content}
        """

    try:
        res = await llm.ainvoke(prompt)
        clean_code = extract_code(res if isinstance(res, str) else res.content)
        new_name = java_file.filename.replace(".java", ".py")
        await log_event(log_callback, f"Converted {new_name}", "SUCCESS", "DEVELOPER")
        return {"python_files": [PythonFile(filename=new_name, content=clean_code, status="draft")]}
    except Exception as e:
        return {"python_files": [PythonFile(filename=java_file.filename, content=f"# Error: {e}", status="error")]}


# 4. REFACTORING SPECIALIST
async def refactor_node(state: dict, log_callback: Callable = None):
    f = state["py_file"]
    mode = state.get("model_mode", "Cloud")
    if f.status != "draft": return {"python_files": [f]}
    if mode == "Local": return {"python_files": [f]}  # Skip for local

    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    await log_event(log_callback, f"Optimizing {f.filename}", "INFO", "REFACTOR")

    prompt = f"""
    Refactor this Python code to be more Pythonic and efficient.
    - Replace loop-indices with enumerate/zip where applicable.
    - Use list comprehensions.
    - Output ONLY code.

    Code:
    {f.content}
    """
    try:
        res = await llm.ainvoke(prompt)
        f.content = extract_code(res if isinstance(res, str) else res.content)
    except:
        pass
    return {"python_files": [f]}


# 5. POLISHER
async def polisher_node(state: dict, log_callback: Callable = None):
    f = state["py_file"]
    mode = state.get("model_mode", "Cloud")
    if f.status != "draft": return {"python_files": [f]}

    llm = ModelFactory.get_llm(mode, "developer", log_callback)

    if mode == "Local":
        prompt = f"Add docstrings to this Python code:\n\n{f.content}"
    else:
        prompt = f"Refine this Python code. Add docstrings. Ensure PEP8. Output ONLY code:\n\n{f.content}"

    try:
        res = await llm.ainvoke(prompt)
        f.content = extract_code(res if isinstance(res, str) else res.content)
        f.status = "polished"
    except:
        pass
    return {"python_files": [f]}


# 6. SECURITY
async def security_scan_node(state: dict, log_callback: Callable = None):
    f = state["py_file"]
    if "requirements" in f.filename: return {"python_files": [f]}
    await log_event(log_callback, f"Sec-Scan {f.filename}", "INFO", "SEC_OPS")
    patterns = [(r"api_key\s*=", "Hardcoded Key"), (r"eval\(", "Unsafe Eval")]
    flags = [desc for pat, desc in patterns if re.search(pat, f.content)]
    if flags:
        f.security_flags = flags
        await log_event(log_callback, "Threats Found", "WARNING", "SEC_OPS", details={"flags": flags})
    else:
        await log_event(log_callback, "Clean", "SUCCESS", "SEC_OPS")
    return {"python_files": [f]}


# 7. TEST GEN
async def test_generator_node(state: dict, log_callback: Callable = None):
    f = state["py_file"]
    mode = state.get("model_mode", "Cloud")
    if f.status == "error" or "requirements" in f.filename: return {}

    llm = ModelFactory.get_llm(mode, "developer", log_callback)
    await log_event(log_callback, f"Writing tests for {f.filename}", "INFO", "TEST_GEN")

    if mode == "Local":
        prompt = f"""
### Instruction:
Complete the following Python Test file for the code provided.

### Source Code:
{f.content}

### Python Test File (test_{f.filename}):
import pytest
from {f.filename.replace('.py', '')} import *

def test_functionality():
    # Write simple assertion
"""
    else:
        prompt = f"Write Pytest tests for this code:\n\n{f.content}\n\nOutput ONLY code."

    try:
        res = await llm.ainvoke(prompt)
        code = extract_code(res if isinstance(res, str) else res.content)
        if mode == "Local" and "import pytest" not in code: code = "import pytest\n" + code
        return {"python_files": [PythonFile(filename=f"test_{f.filename}", content=code, status="test")]}
    except:
        return {}


# 8. TECHNICAL WRITER (FIXED & ROBUST)
async def doc_writer_node(state: AgentState, log_callback: Callable = None):
    """Generates a README.md with Fallback"""
    mode = state.get("model_mode", "Cloud")
    await log_event(log_callback, "Generating Documentation", "INFO", "TECH_WRITER")

    llm = ModelFactory.get_llm(mode, "architect", log_callback)
    files = state.get("python_files", [])

    # Truncate context for safety
    file_list = "\n".join([f.filename for f in files][:15])

    prompt = f"Create a README.md for a Python project with files:\n{file_list}\nInclude Installation and Usage."

    try:
        res = await llm.ainvoke(prompt)
        content = res if isinstance(res, str) else res.content
        # Do NOT use extract_code here as it might strip markdown structure
        clean_content = content.replace("```markdown", "").replace("```", "").strip()
        return {"python_files": [PythonFile(filename="README.md", content=clean_content, status="generated")]}
    except Exception as e:
        # FALLBACK: Ensure README always exists so UI doesn't break
        await log_event(log_callback, f"Doc Gen Failed: {e}. Using Fallback.", "WARNING", "TECH_WRITER")
        fallback_content = "# Project Documentation\n\n*Auto-generation failed. File list:*\n\n" + file_list
        return {"python_files": [PythonFile(filename="README.md", content=fallback_content, status="error")]}


# 9. SYNTAX FIXER
async def syntax_fixer_node(state: dict, log_callback: Callable = None):
    f = state["py_file"]
    mode = state.get("model_mode", "Cloud")
    if "requirements" in f.filename or "README" in f.filename: return {"python_files": [f]}

    try:
        ast.parse(f.content)
        return {"python_files": [f]}
    except SyntaxError as e:
        await log_event(log_callback, f"Syntax Error in {f.filename}. Attempting fix...", "WARNING", "FIXER")
        if mode == "Local":
            lines = f.content.splitlines()
            clean_lines = [l for l in lines if not l.strip().lower().startswith(("sure", "here", "note"))]
            f.content = "\n".join(clean_lines)
            return {"python_files": [f]}

        if mode == "Cloud":
            llm = ModelFactory.get_llm(mode, "developer", log_callback)
            prompt = f"Fix Syntax Error: {e}\nCode:\n{f.content}\nOutput ONLY valid code."
            try:
                res = await llm.ainvoke(prompt)
                f.content = extract_code(res if isinstance(res, str) else res.content)
                await log_event(log_callback, "LLM Fixed Syntax", "SUCCESS", "FIXER")
            except:
                pass

        return {"python_files": [f]}


# 10. QA
async def qa_node(state: AgentState, log_callback: Callable = None):
    files = state["python_files"]
    await log_event(log_callback, f"Final Validation ({len(files)} files)", "INFO", "QA")
    verified = []
    errs = 0
    for f in files:
        if "requirements" in f.filename or "README" in f.filename:
            verified.append(f)
            continue
        try:
            ast.parse(f.content)
            f.status = "verified" if f.status != "test" else "test"
        except SyntaxError as e:
            errs += 1
            f.status = "error"
            f.content = f"# SYNTAX ERROR: {e}\n" + f.content
            await log_event(log_callback, f"Syntax Error in {f.filename}", "ERROR", "QA")
        verified.append(f)
    if errs == 0:
        await log_event(log_callback, "Release Candidate Ready", "SUCCESS", "QA")
    else:
        await log_event(log_callback, f"Build failed with {errs} errors", "WARNING", "QA")
    return {"python_files": verified}


# --- PIPELINE ---
async def run_conversion_pipeline(java_files: List[JavaFile], log_callback: Callable, model_mode: str = "Cloud"):
    t = Timer()
    await log_event(log_callback, f"Engine Start ({model_mode})", "INFO", "SYSTEM")

    # 1. Architect
    arch = await architect_node({"java_code_input": java_files, "model_mode": model_mode}, log_callback)
    if "errors" in arch: return [], "Failed", arch["errors"]

    plan = arch["project_plan"]
    complexity = arch["complexity_level"]
    libs = arch["library_mapping"]

    # 2. Dependency
    dep = await dependency_node(arch, log_callback)

    # 3. Dev (Parallel)
    tasks = [code_converter({**arch, "java_file": f, "model_mode": model_mode}, log_callback) for f in java_files]
    dev_res = await asyncio.gather(*tasks)
    drafts = [f for r in dev_res for f in r["python_files"]]

    # 4. Chain
    async def process(f):
        r = await refactor_node({"py_file": f, "model_mode": model_mode}, log_callback)
        refactored = r["python_files"][0]

        p = await polisher_node({"py_file": refactored, "model_mode": model_mode}, log_callback)
        polished = p["python_files"][0]

        s = await security_scan_node({"py_file": polished, "model_mode": model_mode}, log_callback)
        secured = s["python_files"][0]

        t = await test_generator_node({"py_file": secured, "model_mode": model_mode}, log_callback)

        fixed_source = await syntax_fixer_node({"py_file": secured, "model_mode": model_mode}, log_callback)

        test_file = t.get("python_files", [])
        if test_file:
            fixed_test = await syntax_fixer_node({"py_file": test_file[0], "model_mode": model_mode}, log_callback)
            return fixed_source["python_files"] + fixed_test["python_files"]

        return fixed_source["python_files"]

    chain_res = await asyncio.gather(*[process(f) for f in drafts])
    processed_files = [f for r in chain_res for f in r]

    # 5. Documentation (ENSURE THIS RUNS AND APPENDS)
    doc_res = await doc_writer_node({"python_files": processed_files, "model_mode": model_mode}, log_callback)
    readme = doc_res.get("python_files", [])

    # 6. Final QA (Include README in final payload)
    final_payload = [dep["python_files"][0]] + processed_files + readme
    qa = await qa_node({"python_files": final_payload}, log_callback)

    await log_event(log_callback, f"Finished in {t.stop()}s", "SUCCESS", "SYSTEM")
    return qa["python_files"], plan, []