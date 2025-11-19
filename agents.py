import os
import ast
import asyncio
import time
import logging
import json
import re
from typing import List, Dict, TypedDict, Annotated, Callable, Any
from langgraph.graph import StateGraph, END
import operator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION & MODELS ---
# Architect/Security: Uses Pro model for complex reasoning & safety
llm_architect = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)
# Developer/Polisher/TestGen: Uses Flash model for speed
llm_developer = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)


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
    security_flags: List[str] = []  # NEW: Store security warnings


class AgentState(TypedDict):
    java_code_input: List[JavaFile]
    class_graph: Dict[str, List[str]]  # NEW: Dependency Graph
    project_plan: str
    complexity_level: str
    library_mapping: str
    python_files: Annotated[List[PythonFile], operator.add]
    requirements_txt: str
    errors: List[str]


# --- LOGGING ADAPTER (JSON STRUCTURED) ---
async def log_event(callback: Callable, message: str, level: str = "INFO", service: str = "SYSTEM",
                    details: dict = None):
    """
    Deep Logging Standard: Emits JSON formatted logs for microservice-style observability.
    """
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Construct Structured Log Object
    log_payload = {
        "timestamp": timestamp,
        "level": level,
        "service": service,
        "message": message,
        "meta": details if details else {}
    }

    # 1. Console Output (JSON for parsing)
    print(json.dumps(log_payload))

    # 2. UI Stream (Human Readable Format for Terminal)
    if callback:
        # Format: [SERVICE] Message | {details}
        ui_msg = f"{message}"
        if details:
            ui_msg += f" | {json.dumps(details)}"

        # We pass the 'service' as the 'level' to the UI for color coding purposes (Architect/QA/etc)
        if asyncio.iscoroutinefunction(callback):
            await callback(ui_msg, service)
        else:
            callback(ui_msg, service)


# --- HELPER: TIMER ---
class Timer:
    def __init__(self):
        self.start = time.time()

    def stop(self):
        return round(time.time() - self.start, 3)


# --- AGENT NODES ---

# 1. ARCHITECT AGENT (Deep Analysis + Knowledge Graph)
async def architect_node(state: AgentState, log_callback: Callable = None):
    timer = Timer()
    await log_event(log_callback, "Initiating Static Analysis & Graph Build", "INFO", "ARCHITECT")

    java_files = state["java_code_input"]

    # 1.1 KNOWLEDGE GRAPH CONSTRUCTION (Simulated)
    # Heuristic: Check if File A contains the class name of File B
    class_names = [f.filename.replace(".java", "") for f in java_files]
    dependency_graph = {}

    for jf in java_files:
        current_class = jf.filename.replace(".java", "")
        deps = []
        for other in class_names:
            if other != current_class and other in jf.content:
                deps.append(other)
        dependency_graph[current_class] = deps

    graph_json = json.dumps(dependency_graph, indent=2)
    await log_event(log_callback, "Dependency Knowledge Graph Built", "SUCCESS", "ARCHITECT",
                    details={"nodes": len(class_names), "edges": sum(len(v) for v in dependency_graph.values())})

    # 1.2 Import Analysis
    imports_found = set()
    for jf in java_files:
        for line in jf.content.splitlines():
            if line.strip().startswith("import "):
                imports_found.add(line.strip().replace("import ", "").replace(";", ""))

    # 1.3 Strategic Planning
    context = "\n".join(
        [
            f"File: {f.filename}\nDepends On: {dependency_graph.get(f.filename.replace('.java', ''), [])}\nSnippet: {f.content[:400]}..."
            for f in java_files])

    prompt = ChatPromptTemplate.from_template(
        """
        You are a Principal Software Architect.

        KNOWLEDGE GRAPH (Dependencies):
        {graph}

        DETECTED IMPORTS:
        {imports}

        FILE CONTEXT:
        {context}

        TASK:
        1. Determine Complexity (SIMPLE vs ENTERPRISE).
        2. Map Java Libraries to Python (Spring -> FastAPI, JUnit -> Pytest, etc.).
        3. Create a migration plan accounting for the dependency graph.

        Output JSON:
        {{
            "complexity": "SIMPLE" or "ENTERPRISE",
            "python_libraries": ["list", "of", "pip", "packages"],
            "migration_strategy": "Short summary"
        }}
        """
    )

    try:
        chain = prompt | llm_architect
        response = await chain.ainvoke({"context": context, "imports": list(imports_found), "graph": graph_json})

        content = response.content.replace("```json", "").replace("```", "")
        try:
            data = json.loads(content)
        except:
            start = content.find('{')
            end = content.rfind('}') + 1
            data = json.loads(content[start:end])

        complexity = data.get("complexity", "SIMPLE")
        libs = data.get("python_libraries", [])
        plan = data.get("migration_strategy", "")

        duration = timer.stop()
        await log_event(log_callback, f"Blueprint created in {duration}s", "SUCCESS", "ARCHITECT",
                        details={"complexity": complexity})

        return {
            "project_plan": plan,
            "complexity_level": complexity,
            "library_mapping": ", ".join(libs),
            "class_graph": dependency_graph
        }

    except Exception as e:
        await log_event(log_callback, f"Critical Failure: {str(e)}", "ERROR", "ARCHITECT")
        return {"project_plan": "Error", "errors": [str(e)]}


# 2. DEPENDENCY ANALYST
async def dependency_node(state: AgentState, log_callback: Callable = None):
    libs = state.get("library_mapping", "")
    await log_event(log_callback, "Resolving Python versions", "INFO", "DEP_ANALYST")

    req_content = f"# Generated by Java2Py Engine\n# Source: {libs}\n\npytest==*\npytest-cov==*\n"  # Always add testing libs

    if libs:
        for lib in libs.split(","):
            clean_lib = lib.strip()
            if clean_lib: req_content += f"{clean_lib}==*\n"

    await log_event(log_callback, "Manifest generated", "SUCCESS", "DEP_ANALYST")

    return {
        "requirements_txt": req_content,
        "python_files": [PythonFile(filename="requirements.txt", content=req_content, status="generated")]
    }


# 3. DEVELOPER AGENT
async def code_converter(state: dict, log_callback: Callable = None):
    timer = Timer()
    java_file: JavaFile = state["java_file"]
    plan = state["plan"]
    complexity = state["complexity"]

    await log_event(log_callback, f"Porting {java_file.filename}", "INFO", "DEVELOPER")

    prompt = ChatPromptTemplate.from_template(
        """
        Role: Python Developer.
        Task: Port Java to Python.
        Mode: {complexity}
        Plan: {plan}

        Java Code:
        ```java
        {content}
        ```

        Output ONLY raw Python code.
        """
    )

    try:
        chain = prompt | llm_developer
        response = await chain.ainvoke({
            "plan": plan,
            "complexity": complexity,
            "content": java_file.content
        })

        raw_code = response.content.replace("```python", "").replace("```", "").strip()
        new_filename = java_file.filename.replace(".java", ".py")
        duration = timer.stop()

        await log_event(log_callback, f"Compiled {new_filename}", "SUCCESS", "DEVELOPER",
                        details={"latency": f"{duration}s"})
        return {"python_files": [PythonFile(filename=new_filename, content=raw_code, status="draft")]}

    except Exception as e:
        await log_event(log_callback, f"Failed {java_file.filename}", "ERROR", "DEVELOPER")
        return {"python_files": [PythonFile(filename=java_file.filename, content=f"# Error: {e}", status="error")]}


# 4. POLISHER AGENT
async def polisher_node(state: dict, log_callback: Callable = None):
    py_file: PythonFile = state["py_file"]
    if py_file.status != "draft": return {"python_files": [py_file]}

    await log_event(log_callback, f"Refining {py_file.filename}", "INFO", "POLISHER")

    prompt = ChatPromptTemplate.from_template(
        """
        Role: Senior Reviewer.
        Task: Polish code (Docstrings, PEP8, Imports).

        Code:
        ```python
        {content}
        ```
        Return ONLY code.
        """
    )

    try:
        chain = prompt | llm_developer
        response = await chain.ainvoke({"content": py_file.content})
        polished = response.content.replace("```python", "").replace("```", "").strip()

        py_file.content = polished
        py_file.status = "polished"
        return {"python_files": [py_file]}
    except:
        return {"python_files": [py_file]}


# 5. SECURITY OFFICER AGENT (New Feature)
async def security_scan_node(state: dict, log_callback: Callable = None):
    py_file: PythonFile = state["py_file"]
    if py_file.filename == "requirements.txt" or py_file.status == "error":
        return {"python_files": [py_file]}

    await log_event(log_callback, f"Scanning {py_file.filename} for secrets/vulns", "INFO", "SEC_OPS")

    # Regex Heuristics for Hardcoded Secrets
    suspicious_patterns = [
        (r"(api_key|secret|password|token)\s*=\s*['\"][a-zA-Z0-9]+['\"]", "Hardcoded Secret"),
        (r"eval\(", "Dangerous Eval"),
        (r"exec\(", "Dangerous Exec"),
        (r"0\.0\.0\.0", "Unsafe Binding"),
        (r"subprocess\.call\(", "Shell Injection Risk")
    ]

    flags = []
    for pattern, desc in suspicious_patterns:
        if re.search(pattern, py_file.content, re.IGNORECASE):
            flags.append(desc)

    if flags:
        py_file.security_flags = flags
        await log_event(log_callback, f"VULNERABILITY DETECTED in {py_file.filename}", "WARNING", "SEC_OPS",
                        details={"flags": flags})

        # Inject Security Warning Header
        warning_header = f"'''\n[SECURITY WARNING] \nAuto-Scan detected potential issues: {flags}\nPlease review before deployment.\n'''\n"
        py_file.content = warning_header + py_file.content
    else:
        await log_event(log_callback, f"{py_file.filename} passed security checks", "SUCCESS", "SEC_OPS")

    return {"python_files": [py_file]}


# 6. UNIT TEST GENERATOR AGENT (New Feature)
async def test_generator_node(state: dict, log_callback: Callable = None):
    py_file: PythonFile = state["py_file"]
    # Only generate tests for actual logic files, not requirements or errors
    if py_file.status == "error" or py_file.filename == "requirements.txt": return {}

    await log_event(log_callback, f"Generating Unit Tests for {py_file.filename}", "INFO", "TEST_GEN")

    prompt = ChatPromptTemplate.from_template(
        """
        Role: QA Automation Engineer.
        Task: Write a comprehensive Pytest suite for this module.

        Source Code:
        ```python
        {content}
        ```

        Instructions:
        1. Import pytest.
        2. Cover success and edge cases.
        3. Mock external calls if necessary.
        4. Output ONLY the test code.
        """
    )

    try:
        chain = prompt | llm_developer
        response = await chain.ainvoke({"content": py_file.content})
        test_code = response.content.replace("```python", "").replace("```", "").strip()

        test_filename = f"test_{py_file.filename}"
        await log_event(log_callback, f"Created {test_filename}", "SUCCESS", "TEST_GEN")

        return {"python_files": [PythonFile(filename=test_filename, content=test_code, status="test")]}
    except Exception as e:
        await log_event(log_callback, f"Failed to generate tests for {py_file.filename}", "WARNING", "TEST_GEN")
        return {}


# 7. QA AGENT
async def qa_node(state: AgentState, log_callback: Callable = None):
    files = state["python_files"]
    await log_event(log_callback, f"Final validation of {len(files)} artifacts", "INFO", "QA")

    verified_files = []
    error_count = 0

    for f in files:
        if f.filename == "requirements.txt":
            verified_files.append(f)
            continue

        # Syntax Check
        try:
            ast.parse(f.content)
            f.status = "verified"
        except SyntaxError as e:
            error_count += 1
            await log_event(log_callback, f"{f.filename} Syntax Error", "ERROR", "QA", details={"msg": str(e)})
            f.status = "error"
            f.content = f"# SYNTAX ERROR: {e}\n" + f.content

        verified_files.append(f)

    if error_count == 0:
        await log_event(log_callback, "Release Candidate Ready", "SUCCESS", "QA")
    else:
        await log_event(log_callback, f"Build finished with {error_count} errors", "WARNING", "QA")

    return {"python_files": verified_files}


# --- PIPELINE ORCHESTRATOR ---
async def run_conversion_pipeline(java_files: List[JavaFile], log_callback: Callable):
    total_timer = Timer()
    await log_event(log_callback, f"Engine Initialized ({len(java_files)} files)", "INFO", "SYSTEM")

    # 1. Architect
    arch_state = await architect_node({"java_code_input": java_files}, log_callback)
    plan = arch_state["project_plan"]
    complexity = arch_state.get("complexity_level", "SIMPLE")
    libs = arch_state.get("library_mapping", "")

    if "Error" in plan:
        return [], plan, ["Architect failed"]

    # 2. Dependency
    dep_state = await dependency_node({"library_mapping": libs}, log_callback)
    req_file = dep_state["python_files"][0]

    # 3. Developers (Parallel)
    await log_event(log_callback, "Spawning Parallel Dev Swarm", "INFO", "SYSTEM")
    dev_tasks = [code_converter({"java_file": jf, "plan": plan, "complexity": complexity}, log_callback) for jf in
                 java_files]
    dev_results = await asyncio.gather(*dev_tasks)

    draft_files = []
    for r in dev_results:
        draft_files.extend(r["python_files"])

    # 4. Polishing & Security (Sequential logic per file, Parallel across files)
    # We run Polisher -> Security -> TestGen
    await log_event(log_callback, "Running Post-Processing Pipeline (Polish -> Sec -> Test)", "INFO", "SYSTEM")

    async def process_chain(draft_file):
        # A. Polish
        polish_res = await polisher_node({"py_file": draft_file}, log_callback)
        polished_file = polish_res["python_files"][0]

        # B. Security
        sec_res = await security_scan_node({"py_file": polished_file}, log_callback)
        secured_file = sec_res["python_files"][0]

        # C. Test Gen
        test_res = await test_generator_node({"py_file": secured_file}, log_callback)
        test_file = test_res.get("python_files", [])

        return [secured_file] + test_file

    chain_tasks = [process_chain(f) for f in draft_files]
    chain_results = await asyncio.gather(*chain_tasks)

    # Flatten results
    processed_files = []
    for res_list in chain_results:
        processed_files.extend(res_list)

    # 5. Final QA
    final_payload = [req_file] + processed_files
    qa_state = await qa_node({"python_files": final_payload}, log_callback)

    duration = total_timer.stop()
    await log_event(log_callback, f"Migration Complete in {duration}s", "SUCCESS", "SYSTEM")

    return qa_state["python_files"], plan, []