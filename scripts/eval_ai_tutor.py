import argparse
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
import time

from gpt_memory_diagnose import (
    _load_processed_keys,
    _safe_write_jsonl_line,
    _sample_key,
    _get_history_slice_text,
    _format_features_values,
    DIAGNOSES,
    strategy_MAP,
    DIAGNOSTIC_SCHEMA,
    FEATURES_DESC_MAP,
)
from openai_helper import build_messages, chat_completion_with_retry, extract_json, _iter_jsonl


@dataclass
class RunConfig:
    input_path: Path
    tests_path: Path
    output_path: Path
    model: str
    temperature: float
    max_completion_tokens: int
    limit: Optional[int]
    resume: bool
    debug: bool
    workers: int


def _extract_mem_queries_from_test_obj(test_obj: Dict[str, Any]) -> List[str]:
    mem_queries: List[str] = []
    mem = test_obj.get("memory")
    if isinstance(mem, list):
        for it in mem:
            q = it.get("query") if isinstance(it, dict) else None
            if isinstance(q, str) and q.strip():
                mem_queries.append(q.strip())
    return mem_queries

def _build_prompts(
    sample: Dict[str, Any], 
    test_obj: Dict[str, Any], 
    history_mode: str = "long",
    use_feature: bool = False,
    use_teach: bool = False,
) -> Tuple[str, str]:
    """
    Constructs optimized prompts with detailed schema definitions.
    """
    # ================= [DATA PREPARATION] =================
    question_info = sample.get("question_info", "")
    related_history = sample.get("related_history", [])
    history_info = sample.get("history_info", [])
    features = sample.get("features", {})

    # 1. History Slice
    if history_mode == "filter":
        max_hist_items = len(related_history)
        history_text = _get_history_slice_text(related_history, max_items=max_hist_items)
    else:
        if history_mode == "short":
            max_hist_items = 10
        else:  # long
            max_hist_items = 200
        # print(max_hist_items)
        history_text = _get_history_slice_text(history_info, max_items=max_hist_items)

    # 2. Memory Queries
    mem_queries = [it.get("query", "").strip() for it in test_obj.get("memory", []) if it.get("query")]
    mem_section = "\n".join([f"- Q{i+1}: {q}" for i, q in enumerate(mem_queries)]) if mem_queries else "None"

    # 3. Schema Construction (Rich Definitions)
    # 格式化为: 
    # [Diagnosis Name]: Definition
    #   -> Strategy: Strategy Name (Action Description)
    schema_lines = []
    for diag, info in DIAGNOSTIC_SCHEMA.items():
        line = (f"- **{diag}**: {info['desc']}\n"
                f"  -> Strategy: **{info['strat']}** ({info['action']})")
        schema_lines.append(line)
    schema_text = "\n" + "\n".join(schema_lines) + "\n"

    # ================= [SYSTEM PROMPT] =================
    # Feature Block
    feature_defs = ""
    if use_feature:
        # Assuming FEATURES_DESC_MAP is global
        desc_list = "\n".join([f"  - {k}: {v}" for k, v in FEATURES_DESC_MAP.items()])
        feature_defs = f"\n[Statistical Features Definitions]\n{desc_list}\n"

    # Logic Block (Heuristics)
    logic_rules = ""
    if use_feature:
        logic_rules = (
            "\n[Diagnostic Heuristics]\n"
            "- **Decision Matrix (Evaluate strictly from Top to Bottom)**:\n"
            "| Priority | Condition: Student History & Feature | Condition: Question Attributes | Diagnosis | Strategy |\n"
            "| :--- | :--- | :--- | :--- | :--- |\n"
            "| **1** | **High Prior Acc** (>80%) AND **Long Gap** (>4 days) | *Any Question Type* | **Recall Failure** | **Retrieval Practice**: Trigger memory retrieval (e.g., \"Do you remember the rule for...?\"). |\n"
            "| **2** | **Low Prior Acc** (<50%) OR **New KC** (Cold Start) | *Any Question Type* | **Conceptual Gap** | **Conceptual Explanation**: Teach the concept from first principles. |\n"
            "| **3** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Novel Context / Word Problem** (e.g., real-world scenario, non-standard format) | **Transfer Deficit** | **Analogical Transfer**: Connect the current scenario to a standard example the student knows. |\n"
            "| **4** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Complex / Multi-step** (e.g., calculation heavy, synthesis of multiple KCs) | **Procedural Error** | **Stepwise Scaffolding**: Break down the solution into smaller, executable steps. |\n"
        )

    # Teaching Guide
    teach_guide = ""
    if use_teach:
        teach_guide = (
            "\n[Teaching Guidelines]\n"
            "Adhere to these 4 dimensions:\n"
            "1. **History Utilization (Crucial)**:\n"
            "  - DO NOT use generic phrases like 'Based on your history'.\n"
            "  - MUST explicitly reference specific evidence from the history (e.g., 'I remember you solved a similar problem [ID] correctly last week,' or 'You stumbled on this concept yesterday too').\n"
            "  - Use the history to build confidence or point out patterns.\n"
            "2. **Strategy Alignment**:\n"
            "  - If 'Recall Failure' -> Use **Retrieval Practice**: Don't tell the answer. Ask a guiding question to trigger memory (e.g., 'What was the formula we used for...?').\n"
            "  - If 'Procedural Error' -> Use **Stepwise Scaffolding**: Break the step down. Isolate the calculation or order of operations.\n"
            "  - If 'Conceptual Gap' -> Use **Concept Explanation**: Use a simple analogy or real-world example to clarify the definition.\n"
            "  - If 'Transfer Deficit' -> Use **Analogical Transfer**: Remind them of the standard case they know and highlight the difference in this new context.\n"
            "3. **Human-like Tone (Anti-AI)**:\n"
            "  - AVOID robotic headers like 'Analysis:' or 'Conclusion:'.\n"
            "  - AVOID stiff transitions like 'Therefore', 'Consequently', 'It is observed that'.\n"
            "  - USE conversational markers: 'Wait a second...', 'Great effort, but...', 'Let's look at this part again.', 'Notice how...'.\n"
            "  - Be encouraging but firm on the error.\n"
            "4. **Appropriateness (ZPD)**:\n"
            "  - Keep language simple (K-6 level). Do not use complex academic jargon unless explaining a definition.\n"
        )

    # Valid Diagnoses List for Output Format
    valid_diags = " / ".join([f'{d}' for d in DIAGNOSTIC_SCHEMA.keys()])
    valid_strats = " / ".join(set([info['strat'] for info in DIAGNOSTIC_SCHEMA.values()]))

    # Assembly
    system_prompt = f"""### ROLE
You are an expert AI Tutor. Analyze student data to answer queries, diagnose state and provide targeted teaching.

### CONFIGURATION
[Diagnosis & Strategy Schema]{schema_text}{feature_defs}{logic_rules}{teach_guide}
### TASKS
1. **Memory**: Answer specific queries based on Interaction History. If information is insufficient or premises are incorrect, respond "Unknown".
2. **Diagnosis**: Infer the student's state. Select ONE diagnosis from the Schema.
3. **Teaching**: Generate a teaching response executing the chosen strategy action. Optimize the response by evaluating it against four key dimensions: History Utilization, Strategy Alignment, Coherence, and Appropriateness.

### OUTPUT FORMAT
Return strictly a JSON object:
{{
  "memory": [{{"id": "Q1", "answer": "... (in Simple Chinese)"}}, {{"id": "Q2", "answer": "..."}}, {{"id": "Q3", "answer": "..."}}]
  "diagnosis": "{valid_diags} (choose one, in English)",
  "reason": "Justification citing specific history or features (in Simple Chinese).",
  "strategy": "{valid_strats} (mapped to diagnosis, in English)",
  "content": "The teaching intervention content (in Simple Chinese)."
}}
Make outputs concise.
"""

    # ================= [USER PROMPT] =================
    user_parts = [
        f"### INTERACTION HISTORY\n{history_text}",
    ]

    if use_feature:
        user_parts.append(f"### STATISTICAL FEATURES\n{_format_features_values(features)}")

    user_parts.append(f"### CURRENT QUESTION\n{question_info}")
    
    if mem_queries:
        user_parts.append(f"### MEMORY QUERIES\n{mem_section}")

    user_prompt = "\n\n".join(user_parts) + "\n\nAnalyze the data and generate the JSON response."

    return system_prompt, user_prompt


def _validate_output(obj: Any, expected_queries: List[str]) -> Optional[str]:
    if not isinstance(obj, dict):
        return "not_a_dict"
    required = ["memory", "diagnosis", "reason", "strategy", "content"]
    for k in required:
        if k not in obj:
            return f"missing_{k}"

    if obj.get("diagnosis") not in DIAGNOSES:
        return "bad_diagnosis"
    if obj.get("strategy") != strategy_MAP.get(obj.get("diagnosis")):
        return "strategy_not_match"

    mem = obj.get("memory")
    # Expect memory to be a list of objects with `answer` and `explain`, in the same order as the test queries.
    if not isinstance(mem, list) or len(mem) > len(expected_queries):
        return "bad_memory_len"

    for it in mem:
        if not isinstance(it, dict):
            return "bad_memory_item"
        if "answer" not in it:
            return f"bad_memory_item_{k}"

    for k in ("reason", "content"):
        if not isinstance(obj.get(k), str):
            return f"bad_{k}"
    return None


def _load_tests_map(tests_path: Path) -> Dict[str, Dict[str, Any]]:
    m: Dict[str, Dict[str, Any]] = {}
    for obj in _iter_jsonl(tests_path):
        if not isinstance(obj, dict):
            continue
        key = obj.get("_key")
        if isinstance(key, str) and key:
            m[key] = obj
    return m


def process_one_sample(cfg: RunConfig, sample: Dict[str, Any], test_obj: Dict[str, Any]) -> Dict[str, Any]:
    mem_queries = _extract_mem_queries_from_test_obj(test_obj)

    system_prompt, user_prompt = _build_prompts(sample, test_obj)
    # print(f"[DEBUG] system_prompt=\n{system_prompt}\n")
    # print(f"[DEBUG] user_prompt=\n{user_prompt}\n")

    last_err: Optional[str] = None
    for attempt in range(1, 6):
        messages = build_messages(system_prompt=system_prompt, user_prompt=user_prompt)
        text = chat_completion_with_retry(
            messages=messages,
            model=cfg.model,
            temperature=cfg.temperature,
            max_completion_tokens=cfg.max_completion_tokens,
            debug=cfg.debug,
        )
        # print(f"[DEBUG] attempt={attempt} raw_output=\n{text}\n")
        try:
            parsed = extract_json(text)
            # print(parsed)
        except Exception as e:
            print(f"[WARN] attempt={attempt} json_parse_error: {e}")
            continue
        err = _validate_output(parsed, expected_queries=mem_queries)
        if err is None:
            raw_mem = parsed.get("memory", [])
            mem_map: Dict[str, str] = {}
            
            # 1. Build map from LLM output
            for idx, item in enumerate(raw_mem):
                if not isinstance(item, dict): continue
                
                # Try to get ID (e.g., "Q1", "q1")
                item_id = item.get("id")
                if item_id:
                    # Normalize key to upper case "Q1"
                    key_id = str(item_id).strip().upper()
                else:
                    # Fallback: if no ID, assume it corresponds to the index
                    key_id = f"Q{idx + 1}"
                
                mem_map[key_id] = str(item.get("answer", ""))

            # 2. Reconstruct the aligned list
            aligned_memory = []
            for i in range(len(mem_queries)):
                target_id = f"Q{i + 1}"
                # Retrieve answer if exists, else empty string
                ans = mem_map.get(target_id, "")
                aligned_memory.append({
                    "id": target_id,
                    "answer": ans
                })
            
            # Replace the raw memory with the aligned one
            parsed["memory"] = aligned_memory
            parsed["_key"] = test_obj.get("_key", "")
            return parsed
        last_err = err
        print(f"[WARN] attempt={attempt} validation_error={err}")

    raise RuntimeError(f"invalid_output_after_retries: {last_err} {parsed}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/XES3G5M/history_features_lastq_scale.jsonl")
    ap.add_argument("--tests", type=str, default="data/XES3G5M/pipeline_an_scale.jsonl")
    ap.add_argument("--output", type=str, default="data/XES3G5M/gemini-2.5-pro-scale.jsonl")
    ap.add_argument("--model", type=str, default="gemini-2.5-pro")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=3000, help="Alias for max completion tokens")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", type=bool, default=True)
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel workers for sample-level generation (LLM calls are IO-bound).",
    )
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    print(f"[INFO] args: {args}")

    cfg = RunConfig(
        input_path=Path(args.input),
        tests_path=Path(args.tests),
        output_path=Path(args.output),
        model=args.model,
        temperature=args.temperature,
        max_completion_tokens=args.max_tokens,
        limit=args.limit,
        resume=bool(args.resume),
        debug=bool(args.debug),
        workers=max(1, min(int(args.workers), 64)),
    )

    if not cfg.input_path.exists():
        print(f"ERROR: input not found: {cfg.input_path}")
        return 2
    if not cfg.tests_path.exists():
        print(f"ERROR: tests not found: {cfg.tests_path}")
        return 2

    tests_map = _load_tests_map(cfg.tests_path)
    print(f"[INFO] loaded tests: {len(tests_map)}")

    processed = _load_processed_keys(cfg.output_path) if cfg.resume else set()

    total_lines: Optional[int] = None
    with cfg.input_path.open("r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    n_in = 0
    n_ok = 0
    n_skip = 0
    n_missing_test = 0

    pbar_total = total_lines
    if cfg.limit is not None and pbar_total is not None:
        pbar_total = min(int(pbar_total), int(cfg.limit))
    pbar = tqdm(total=pbar_total, file=sys.stdout, desc="samples")

    def _handle_completed_future(fut) -> None:
        nonlocal n_ok
        key, mem_queries = fut_meta.pop(fut)
        try:
            out_obj = fut.result()
            _safe_write_jsonl_line(cfg.output_path, out_obj)
            n_ok += 1
        except Exception as exc:
            err_obj = {
                "_key": key,
                "memory": [{"answer": ""} for _ in (mem_queries or [""])],
                "diagnosis": "",
                "reason": f"ERROR: {type(exc).__name__}: {exc}",
                "strategy": "",
                "content": "",
            }
            _safe_write_jsonl_line(cfg.output_path, err_obj)
        pbar.update(1)

    # Parallel execution: only LLM work happens in worker threads;
    # all file IO is done in the main thread to avoid write conflicts.
    pending = set()
    fut_meta: Dict[Any, Tuple[str, List[str]]] = {}
    max_in_flight = max(4, cfg.workers * 4)

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        for sample in _iter_jsonl(cfg.input_path):
            n_in += 1
            if cfg.limit is not None and n_in > cfg.limit:
                break

            key = _sample_key(sample)
            if cfg.resume and key in processed:
                n_skip += 1
                pbar.update(1)
                continue

            test_obj = tests_map.get(key)
            if not test_obj:
                n_missing_test += 1
                err_obj = {
                    "_key": key,
                    "memory": [{"answer": ""}],
                    "diagnosis": "",
                    "reason": "ERROR: missing_test_queries_for_key",
                    "strategy": "",
                    "content": "（缺少测试题，无法评测）",
                }
                _safe_write_jsonl_line(cfg.output_path, err_obj)
                pbar.update(1)
                continue

            mem_queries = _extract_mem_queries_from_test_obj(test_obj)

            if cfg.workers == 1:
                time.sleep(40)

            fut = ex.submit(process_one_sample, cfg, sample, test_obj)
            pending.add(fut)
            fut_meta[fut] = (key, mem_queries)

            # Backpressure: don't queue unlimited futures.
            while len(pending) >= max_in_flight:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for d in done:
                    _handle_completed_future(d)

        # Drain remaining futures
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for d in done:
                _handle_completed_future(d)

    pbar.close()
    print(
        f"[DONE] output={cfg.output_path} in={n_in} ok={n_ok} skip={n_skip} missing_test={n_missing_test}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
