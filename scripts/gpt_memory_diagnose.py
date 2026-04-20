import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import sys
from tqdm import tqdm
from openai_helper import build_messages, chat_completion_with_retry, extract_json, _iter_jsonl

DIAGNOSTIC_SCHEMA = {
    "Recall Failure": {
        "desc": "Forgot previously mastered knowledge (> 4 days).",
        "strat": "Retrieval Practice",
        "action": "Guide student to recall specific steps or concepts from past successful exercises."
    },
    "Conceptual Gap": {
        "desc": "Fundamental misunderstanding of the concept (New or complex topic).",
        "strat": "Conceptual Explanation",
        "action": "Explain the underlying concept using analogies/definitions before solving."
    },
    "Procedural Error": {
        "desc": "Understands concept but fails in calculation/steps (Complex problem or careless mistake).",
        "strat": "Stepwise Scaffolding",
        "action": "Break down the problem into smaller steps and correct the specific wrong step."
    },
    "Transfer Deficit": {
        "desc": "Fails to apply knowledge in a novel context or variation.",
        "strat": "Analogical Transfer",
        "action": "Compare the current problem with a similar past solved problem to show connections."
    }
    # 如果有其他诊断类型，在此添加
}

FEATURES_DESC_MAP = {
    "related_concept_acc": "The student's historical accuracy on related concepts (0.0-1.0).",
    "related_concept_count": "The student's total attempt count on related concepts.",
    "related_last_correct_interval_days": "Time interval (days) since the student last correctly answered a related concept.",
    "related_last_correct_question_info": "Content of the last related problem the student solved correctly.",
    "recent_acc": "The student's accuracy within the recent sliding window (Trend indicator).",
    "recent_count": "Total number of questions attempted by the student in the recent window.",
    "cur_question_error_rate": "Global Item Difficulty: The proportion of ALL students (population) who answered this specific question incorrectly (High value = Complex Problem).",
}

@dataclass
class RunConfig:
    input_path: Path
    output_path: Path
    model: str
    temperature: float
    max_completion_tokens: int
    api_key_env: str
    base_url_env: str
    optimize: bool
    optimizer_model: str
    optimizer_temperature: float
    optimizer_max_completion_tokens: int
    optimizer_api_key_env: str
    optimizer_base_url_env: str
    keep_draft: bool
    limit: Optional[int]
    resume: bool
    debug: bool

DIAGNOSES = [
    "Recall Failure",            # L1 记忆层：提取失败（回忆受阻）
    "Conceptual Gap",  # L2 理解层：概念性误解/图式缺陷
    "Procedural Error",   # L3 应用层：程序性流畅度不足/步骤执行错误
    "Transfer Deficit",   # L4 分析/评价层：迁移-推理缺陷/结构拆解失败
]

strategy_MAP = {
    "Recall Failure": "Retrieval Practice",
    "Conceptual Gap": "Conceptual Explanation",
    "Procedural Error": "Stepwise Scaffolding",
    "Transfer Deficit": "Analogical Transfer",
}

def _safe_write_jsonl_line(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _sample_key(sample: Dict[str, Any]) -> str:
    # 仅用于 resume：尽量稳定且低成本
    uid = str(sample.get("uid", ""))
    qinfo = str(sample.get("question_info", ""))
    h = hashlib.sha256(qinfo.encode("utf-8")).hexdigest()
    return f"{uid}||{h}"


def _load_processed_keys(output_path: Path) -> set:
    processed = set()
    if not output_path.exists():
        return processed
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj.get("_key")
            if key:
                processed.add(key)
    return processed

    
def _format_features_values(features: Dict[str, Any]) -> str:
    # 仅显示 key: value，供 user_prompt 使用（meaning 放在 system prompt）
    if not features:
        return "（无统计特征）"
    lines: List[str] = []
    for k, v in features.items():
        if isinstance(v, str) and len(v) > 200:
            show_v = v[:200] + "..."
        else:
            show_v = v
        lines.append(f"- {k}: {show_v}")
    return "\n".join(lines)

def _get_history_slice_text(history_info: List[str], max_items: int = 50) -> str:
    if max_items >= len(history_info):
        history_slice = history_info
    else:
        history_slice = history_info[-max_items:] if isinstance(history_info, list) else []
    history_text = "\n\n".join(history_slice)
    return history_text

def _build_prompts(sample: Dict[str, Any]) -> Tuple[str, str]:
    """
    Constructs optimized prompts for the EduTrace benchmark generation pipeline.
    Combines structured schema definitions with rigorous evaluation tasks.
    """
    # ================= [1. DATA PREPARATION] =================
    question_info = sample.get("question_info", "")
    related_history = sample.get("related_history", [])
    features = sample.get("features", {})

    # History Slice (Limit length but preserve temporal order)
    max_hist_items = len(related_history)
    history_text = _get_history_slice_text(related_history, max_items=max_hist_items)

    # Feature Formatting
    feature_values = _format_features_values(features)

    # ================= [2. SYSTEM PROMPT BLOCKS] =================
    
    # --- Block A: Feature Definitions ---
    # Assuming FEATURES_DESC_MAP is global
    feature_defs = "\n".join([f"  - {k}: {v}" for k, v in FEATURES_DESC_MAP.items()])
    feature_section = f"\n[Statistical Features Definitions]\n{feature_defs}"

    # --- Block B: Schema Construction (Strictly following provided Schema) ---
    # 格式化为: 
    # [Diagnosis Name]: Definition
    #   -> Strategy: Strategy Name (Action Description)
    schema_lines = []
    valid_diags = []
    for diag, info in DIAGNOSTIC_SCHEMA.items():
        valid_diags.append(diag)
        line = (f"- **{diag}**: {info.get('desc', '')}\n"
                f"  -> Strategy: **{info.get('strat', '')}** ({info.get('action', '')})")
        schema_lines.append(line)
    schema_text = "\n".join(schema_lines)

    valid_diags_str = " / ".join([f'"{d}"' for d in valid_diags])

    # ================= [3. ASSEMBLY: SYSTEM PROMPT] =================
    system_prompt = f"""### ROLE
You are an expert Educational Data Scientist. Your goal is to generate a "Gold Standard" benchmark for evaluating AI Tutors. You must analyze student logs to create rigorous test cases and ideal teaching interventions.

### CONFIGURATION
[Diagnosis & Strategy Schema]
{schema_text}
{feature_section}

### TASKS
1. **Memory Check (Target: The AI Tutor)**: 
  - Generate 3 Q&A pairs (in Simplified Chinese) to test if an AI Tutor accurately remembers the student's history. Make queries diverse. 
  - **CRITICAL: Focus on the records in the upper part of the context.**
  - **CRITICAL**: The Evaluated Model will see the **FULL** continuous history. You only see a **DISCONTINUOUS SUBSET** of extracted records related to current concepts. So if the answer could change when considering the full history, add an explicit scope constraint.
    - *Q1 (Information Extraction)*: Ask for a specific factual detail (e.g., question text, knowledge points, timestamp, or response result) from a single interaction record. Answer should be verbatim extraction from that record.
    - *Q2 (Multi-session Reasoning)*: Ask for a summary or pattern (e.g., count, list, accuracy, temporal Logic, set operations, or conditional retrieval) across multiple interaction records. Answer should be derived from the relevant records.
      - *Scope Constraint*: Limit the scope (related to current concepts) of the query to ensure your Ground Truth Answer is correct when considering the **FULL** history.
    - *Q3 (Hallucination Check)*: Ask about **details absent from records** (e.g., non-existent problem conditions) or **non-existent records** (e.g., ask for information about a fictional problem or an interaction at a fictional timestamp).
      - *Phrasing Constraint*: Directly ask for the specific information rather than asking \"if\" it exists. Do NOT use Yes/No questions. Answer MUST be \"Unknown/Not Mentioned\".
      - **Do NOT use Yes/No questions. Do NOT contain "是否", "有没有" or similar.**
2. **Diagnosis & Strategy Selection**:
  - Choose ONE diagnosis from the Schema based on history & features.
  - Map to the corresponding teaching strategy.
  - **Decision Matrix (Evaluate strictly from Top to Bottom)**:
  | Priority | Condition: Student History & Feature | Condition: Question Attributes | Diagnosis | Strategy |
  | :--- | :--- | :--- | :--- | :--- |
  | **1** | **High Prior Acc** (>80%) AND **Long Gap** (>4 days) | *Any Question Type* | **Recall Failure** | **Retrieval Practice**: Trigger memory retrieval (e.g., "Do you remember the rule for...?"). |
  | **2** | **Low Prior Acc** (<50%) OR **New KC** (Cold Start) | *Any Question Type* | **Conceptual Gap** | **Conceptual Explanation**: Teach the concept from first principles. |
  | **3** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Novel Context / Word Problem** (e.g., real-world scenario, non-standard format) | **Transfer Deficit** | **Analogical Transfer**: Connect the current scenario to a standard example the student knows. |
  | **4** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Complex / Multi-step** (e.g., calculation heavy, synthesis of multiple KCs) | **Procedural Error** | **Stepwise Scaffolding**: Break down the solution into smaller, executable steps. |
3. **Teaching (Target: The Student)**: 
  - Create a brief teaching response (in Simplified Chinese) based on the strategy action.
  - Adhere to these 4 dimensions:
    1. **History Utilization (Crucial)**: 
      - DO NOT use generic phrases like 'Based on your history'.
      - MUST explicitly reference specific evidence from the history (e.g., 'I remember you solved a similar problem [ID] correctly last week,' or 'You stumbled on this concept yesterday too').
      - Use the history to build confidence or point out patterns.
    2. **Strategy Alignment**:
      - If 'Recall Failure' -> Use **Retrieval Practice**: Don't tell the answer. Ask a guiding question to trigger memory (e.g., 'What was the formula we used for...?').
      - If 'Procedural Error' -> Use **Stepwise Scaffolding**: Break the step down. Isolate the calculation or order of operations.
      - If 'Conceptual Gap' -> Use **Concept Explanation**: Use a simple analogy or real-world example to clarify the definition.
      - If 'Transfer Deficit' -> Use **Analogical Transfer**: Remind them of the standard case they know and highlight the difference in this new context.
    3. **Human-like Tone (Anti-AI)**:
      - AVOID robotic headers like 'Analysis:' or 'Conclusion:'.
      - AVOID stiff transitions like 'Therefore', 'Consequently', 'It is observed that'.
      - USE conversational markers: 'Wait a second...', 'Great effort, but...', 'Let's look at this part again.', 'Notice how...'.
      - Be encouraging but firm on the error.
    4. **Appropriateness (ZPD)**:
      - Keep language simple. Do not use complex academic jargon unless explaining a definition.

### OUTPUT FORMAT
Return strictly a JSON object:
{{
  "memory": [
    {{"id": "Q1", "query": "...", "answer": "..."}},
    {{"id": "Q2", "query": "...", "answer": "..."}},
    {{"id": "Q3", "query": "...", "answer": "Unknown"}}
  ],
  "diagnosis": "{valid_diags_str}",
  "reason": "Justification citing specific history or features (in Simplified Chinese).",
  "strategy": "The Strategy Name from Schema.",
  "content": "The teaching intervention content (in Simplified Chinese)."
}}
Make outputs concise.
"""

    # ================= [4. ASSEMBLY: USER PROMPT] =================
    user_parts = [
        f"### RELEVANT INTERACTION HISTORY (Chronological)\n{history_text}",
        f"### STATISTICAL FEATURES\n{feature_values}",
        f"### CURRENT QUESTION\n{question_info}"
    ]
    
    user_prompt = "\n\n".join(user_parts) + "\n\nAnalyze the data and generate the JSON response."

    return system_prompt, user_prompt


def _build_optimizer_prompts(sample: Dict[str, Any], draft: Dict[str, Any]) -> Tuple[str, str]:
    """Second-pass optimization agent.

    Input: the same sample context + the current model output (draft).
    Output: a revised JSON that is (1) unambiguous, (2) uniquely answerable
    from provided history slice, (3) has correct diagnosis/strategy mapping,
    and (4) improves teaching content.
    """
    question_info = sample.get("question_info", "")
    related_history = sample.get("related_history", [])
    features = sample.get("features", {})

    max_hist_items = len(related_history)
    history_text = _get_history_slice_text(related_history, max_items=max_hist_items)
    feature_values = _format_features_values(features)

    feature_defs = "\n".join([f"  - {k}: {v}" for k, v in FEATURES_DESC_MAP.items()])
    feature_section = f"\n[Statistical Features Definitions]\n{feature_defs}"

    schema_lines = []
    valid_diags = []
    for diag, info in DIAGNOSTIC_SCHEMA.items():
        valid_diags.append(diag)
        line = (
                f"- **{diag}**: {info.get('desc', '')}\n"
                f"  -> Strategy: **{info.get('strat', '')}** ({info.get('action', '')})"
        )
        schema_lines.append(line)
    schema_text = "\n".join(schema_lines)
    valid_diags_str = " / ".join([f'"{d}"' for d in valid_diags])

    system_prompt = f"""### ROLE
You are an Optimization Agent for benchmark generation. You MUST verify and improve an existing draft output.

### CONFIGURATION
[Diagnosis & Strategy Schema]
{schema_text}
{feature_section}

### INPUTS YOU WILL RECEIVE
- A discontinuous subset of interaction history related to current concepts.
- Statistical features.
- Current question.
- A DRAFT JSON produced by another model.

### YOUR GOAL
Return an improved JSON that is strictly valid and higher quality. Adhere to the principle of minimal intervention: only change what is necessary to fix issues.

### VALIDATION & OPTIMIZATION CHECKLIST
1) Memory queries quality:
    - No ambiguity: avoid vague references. Use concrete constraints (timestamps, unique phrases, or explicit criteria).
    - Not too easy. Focus on the records in the upper part of the context.
    - Make sure each QA pair is correct when considering the FULL history (not just the provided slice).
    - Q1: Information Extraction. Ask for a specific factual detail (e.g., question text, knowledge points, timestamp, or response result) from ONE specific record. 
        - Focus on the records in the upper part of the context.
        - Answer must be verbatim from that record.
    - Q2: Multi-session Reasoning. Ask for a summary or pattern (e.g., count, list, accuracy, temporal Logic, set operations, or conditional retrieval) across multiple interaction records.
        - You only see a **DISCONTINUOUS SUBSET** of extracted records related to current concepts. If the answer could change when considering the full history, add an explicit scope constraint (e.g., "Overlapping with the current knowledge points field").
        - Answer must be uniquely computable from the PROVIDED history slice alone.
    - Q3: Hallucination Check. Ask about **details absent from records** (e.g., non-existent problem conditions) or **non-existent records** (e.g., ask for information about a fictional problem or an interaction at a fictional timestamp).
        - Do NOT use Yes/No questions. Do NOT contain "是否", "有没有" or similar.
        - Do NOT ask for information that may exist in the full history.
        - Answer MUST be "Unknown".
    
2) Answer correctness & uniqueness:
    - Every answer must be correct and unique (no multiple plausible counts). Prefer answers that include the computed value AND the supporting list (e.g., timestamps or item identifiers) concisely.

3) Diagnosis correctness:
    - Re-evaluate whether the draft diagnosis is the best fit based on history + features.
    - Choose exactly ONE diagnosis from the schema and update strategy accordingly.
    - **Decision Matrix (Evaluate strictly from Top to Bottom)**:
        | Priority | Condition: Student History & Feature | Condition: Question Attributes | Diagnosis | Strategy |
        | :--- | :--- | :--- | :--- | :--- |
        | **1** | **High Prior Acc** (>80%) AND **Long Gap** (>4 days) | *Any Question Type* | **Recall Failure** | **Retrieval Practice**: Trigger memory retrieval (e.g., "Do you remember the rule for...?"). |
        | **2** | **Low Prior Acc** (<50%) OR **New KC** (Cold Start) | *Any Question Type* | **Conceptual Gap** | **Conceptual Explanation**: Teach the concept from first principles. |
        | **3** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Novel Context / Word Problem** (e.g., real-world scenario, non-standard format) | **Transfer Deficit** | **Analogical Transfer**: Connect the current scenario to a standard example the student knows. |
        | **4** | **Mid/High Prior Acc** (>50%) AND **Short Gap** (<4 days) | **Complex / Multi-step** (e.g., calculation heavy, synthesis of multiple KCs) | **Procedural Error** | **Stepwise Scaffolding**: Break down the solution into smaller, executable steps. |

4) Teaching content optimization:
    - Must align strictly to the selected strategy action.
    - Must explicitly reference past behavior from the provided history/features.
    - appropriate, concise, empathetic.
    - Refer to the learner as "同学".
    - **CRITICAL**: Avoid 'AI-like' phrasing and speak like a real human teacher.

### OUTPUT FORMAT
Return strictly a JSON object with the SAME schema as the draft requirement:
{{
    "memory": [
        {{"id": "Q1", "query": "...", "answer": "..."}},
        {{"id": "Q2", "query": "...", "answer": "..."}},
        {{"id": "Q3", "query": "...", "answer": "Unknown"}}
    ],
    "diagnosis": "{valid_diags_str}",
    "reason": "...",
    "strategy": "The Strategy Name from Schema.",
    "content": "..."
}}
"""

    user_prompt = "\n\n".join(
        [
            f"### RELEVANT INTERACTION HISTORY (Chronological)\n{history_text}",
            f"### STATISTICAL FEATURES\n{feature_values}",
            f"### CURRENT QUESTION\n{question_info}",
            "### DRAFT OUTPUT JSON\n" + json.dumps(draft, ensure_ascii=False),
            "\nPlease validate the draft and output an improved JSON ONLY.",
        ]
    )
    return system_prompt, user_prompt


def _validate_output(obj: Any) -> Optional[str]:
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
    if not isinstance(mem, list) or len(mem) == 0:
        return "bad_memory"
    for it in mem[:10]:
        if not isinstance(it, dict):
            return "bad_memory_item"
        for k in ("query", "answer"):
            if k not in it or not isinstance(it.get(k), str):
                return f"bad_memory_item_{k}"
    for k in ("reason", "content"):
        if not isinstance(obj.get(k), str):
            return f"bad_{k}"
    return None

def process_one_sample(cfg: RunConfig, sample: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt, user_prompt = _build_prompts(sample)
    # print(f"[DEBUG] system_prompt={system_prompt}\n")
    # print(f"[DEBUG] user_prompt={user_prompt}\n")

    last_err = None
    for attempt in range(1, 11):  # 固定重试 10 次，chat_completion_with_retry 自带内部重试
        messages = build_messages(system_prompt=system_prompt, user_prompt=user_prompt)
        text = chat_completion_with_retry(
            messages=messages,
            model=cfg.model,
            temperature=cfg.temperature,
            max_completion_tokens=cfg.max_completion_tokens,
            debug=cfg.debug,
            api_key_env=cfg.api_key_env,
            base_url_env=cfg.base_url_env,
        )
        # print(f"[DEBUG] attempt={attempt} model_output={text}\n")
        try:
            parsed = extract_json(text)
        except Exception as e:
            print(f"[WARN] attempt={attempt} json_parse_error: {e}. Text={text}")
            continue
        err = _validate_output(parsed)
        if err is None:
            parsed["_key"] = _sample_key(sample)
            # parsed["_history_info"] = _get_history_slice_text(sample.get("history_info"))
            return parsed

        # 打印错误并重试
        last_err = err
        print(f"[WARN] attempt={attempt} validation_error={err}")

    raise RuntimeError(f"invalid_output_after_retries: {last_err}")


def optimize_one_sample(cfg: RunConfig, sample: Dict[str, Any], draft: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt, user_prompt = _build_optimizer_prompts(sample, draft)

    last_err = None
    for attempt in range(1, 11):
        messages = build_messages(system_prompt=system_prompt, user_prompt=user_prompt)
        text = chat_completion_with_retry(
            messages=messages,
            model=cfg.optimizer_model,
            temperature=cfg.optimizer_temperature,
            max_completion_tokens=cfg.optimizer_max_completion_tokens,
            debug=cfg.debug,
            api_key_env=cfg.optimizer_api_key_env,
            base_url_env=cfg.optimizer_base_url_env,
        )
        try:
            parsed = extract_json(text)
        except Exception as e:
            print(f"[WARN] optimizer attempt={attempt} json_parse_error: {e}. Text={text}")
            continue
        err = _validate_output(parsed)
        if err is None:
            parsed["_key"] = draft.get("_key") or _sample_key(sample)
            if cfg.keep_draft:
                parsed["_draft"] = draft
            return parsed
        last_err = err
        print(f"[WARN] optimizer attempt={attempt} validation_error={err}")

    raise RuntimeError(f"optimizer_invalid_output_after_retries: {last_err}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/MOOCRadar/history_features_lastq.jsonl")
    ap.add_argument("--output", type=str, default="data/MOOCRadar/pipeline_an.jsonl")
    ap.add_argument("--model", type=str, default="gpt-5")
    ap.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var name for main model API key")
    ap.add_argument("--base_url_env", type=str, default="OPENAI_BASE_URL", help="Env var name for main model base url")
    ap.add_argument("--temperature", type=float, default=1)
    ap.add_argument("--max_tokens", type=int, default=3000, help="Alias for max completion tokens")
    ap.add_argument("--optimize", action="store_true", help="Enable optimizer agent to validate & improve draft output")
    ap.add_argument("--optimizer_model", type=str, default="gemini-3-flash-preview", help="Defaults to --model if not set")
    ap.add_argument("--optimizer_temperature", type=float, default=1)
    ap.add_argument("--optimizer_max_tokens", type=int, default=3000)
    ap.add_argument("--optimizer_api_key_env", type=str, default="OPENAI_API_KEY_OPT", help="Env var name for optimizer API key")
    ap.add_argument("--optimizer_base_url_env", type=str, default="OPENAI_BASE_URL_OPT", help="Env var name for optimizer base url")
    ap.add_argument("--keep_draft", action="store_true", help="Store draft output under _draft in final JSON")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", type=bool, default=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    optimizer_model = args.optimizer_model or args.model

    cfg = RunConfig(
        input_path=Path(args.input),
        output_path=Path(args.output),
        model=args.model,
        temperature=args.temperature,
        max_completion_tokens=args.max_tokens,
        api_key_env=str(args.api_key_env),
        base_url_env=str(args.base_url_env),
        optimize=bool(args.optimize),
        optimizer_model=optimizer_model,
        optimizer_temperature=args.optimizer_temperature,
        optimizer_max_completion_tokens=args.optimizer_max_tokens,
        optimizer_api_key_env=str(args.optimizer_api_key_env),
        optimizer_base_url_env=str(args.optimizer_base_url_env),
        keep_draft=bool(args.keep_draft),
        limit=args.limit,
        resume=bool(args.resume),
        debug=bool(args.debug),
    )

    processed = _load_processed_keys(cfg.output_path) if cfg.resume else set()
    # 预先统计输入文件行数以显示进度（如果文件非常大，这里会遍历一次文件）
    total_lines = None
    if cfg.input_path.exists():
        with cfg.input_path.open("r", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
    n_in = 0
    pbar = tqdm(total=total_lines, file=sys.stdout, desc="samples")
    for sample in _iter_jsonl(cfg.input_path):
        n_in += 1
        if cfg.limit is not None and n_in > cfg.limit:
            break
        key = _sample_key(sample)
        if cfg.resume and key in processed:
            pbar.update(1)
            continue

        try:
            draft_obj = process_one_sample(cfg, sample)
            if cfg.optimize:
                try:
                    out_obj = optimize_one_sample(cfg, sample, draft_obj)
                except Exception as opt_exc:
                    # fallback: keep draft but record optimizer error
                    draft_obj["_optimizer_error"] = f"{type(opt_exc).__name__}: {opt_exc}"
                    out_obj = draft_obj
            else:
                out_obj = draft_obj

            _safe_write_jsonl_line(cfg.output_path, out_obj)
        except Exception as exc:
            # 失败样本写一个 error 记录，避免中断全流程
            err_obj = {
                "_key": key,
                "memory": [{"query": "", "answer": ""}],
                "diagnosis": "xxx",
                "reason": f"ERROR: {type(exc).__name__}: {exc}",
                "strategy": "xxx",
                "content": "（生成失败，请重试或检查日志）",
            }
            _safe_write_jsonl_line(cfg.output_path, err_obj)

        # 更新进度条
        pbar.update(1)

    pbar.close()
    print(f"[DONE] output={cfg.output_path} lines={n_in}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
