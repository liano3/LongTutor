import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm
from collections import defaultdict

from rouge_score import rouge_scorer  # type: ignore

from openai_helper import build_messages, chat_completion_with_retry, extract_json, _iter_jsonl


MEM_TYPES = [
    "Information Extraction",
    "Multi-session Reasoning",
    "Hallucination Check",
]


def _exact_match_memory(gold_q: Dict[str, str], pred_q: Dict[str, str]) -> bool:
    return (
        _norm_text(pred_q.get("answer")) == _norm_text(gold_q.get("answer"))
    )

def _norm_text(s: Any) -> str:
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    # normalize whitespace only; avoid over-aggressive normalization
    return " ".join(s.strip().split())

def _safe_int(x: Any) -> Optional[int]:
    try:
        v = int(x)
    except Exception:
        return None
    return v


def _gpt_json(cfg, system: str, user: str, validate) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    last_err: Optional[str] = None
    for _ in range(cfg.max_retries):
        text = chat_completion_with_retry(
            messages=build_messages(system_prompt=system, user_prompt=user),
            model=cfg.model,
            temperature=cfg.temperature,
            max_completion_tokens=cfg.max_completion_tokens,
            # avoid nested retry loops
            max_retries=1,
            debug=cfg.debug,
        )
        try:
            obj = extract_json(text)
        except Exception as e:
            last_err = f"json_parse_error:{e}"
            continue
        if not isinstance(obj, dict):
            last_err = "not_a_dict"
            continue
        err = validate(obj)
        if err is None:
            return obj, None
        last_err = err
    return None, last_err


@dataclass
class GradeConfig:
    model: str
    temperature: float
    max_completion_tokens: int
    max_retries: int
    debug: bool


def _grade_content_with_gpt(
    cfg: GradeConfig,
    pred_content: str,
    gold_content: str,
) -> Tuple[Optional[Dict[str, int]], Optional[str], Optional[str]]:
    """Return (scores, reason, err).

    scores includes: history_score/strategy_score/coherence_score/comprehension_score/overall_score (1..5).
    """
    system_prompt = (
        "You are a strict educational content evaluator. "
        "Compare the MODEL response to the GOLD reference. The provided GOLD reference represents **one possible high-quality answer**."
        "Evaluate along these four specific dimensions on a 1-5 scale (1=very poor, 2=poor, 3=acceptable, 4=good, 5=excellent). "
        "Use the following detailed rubric:\n\n"
        "1) History Utilization (history_score):\n"
        "- Did the MODEL use the student's learning history to transition and connect new knowledge?\n"
        "- Was the usage appropriate (supports the current step) vs. forced/irrelevant?\n"
        "2) Strategy Alignment (strategy_score):\n"
        "- Is the approach precise (targets the same misconception/goal) rather than generic help?\n"
        "3) Coherence (coherence_score):\n"
        "- Logical consistency: no contradictions; steps follow from each other.\n"
        "- Language fluency: clear structure, natural phrasing; reads like a real helpful tutor.\n"
        "4) Comprehension & Difficulty (comprehension_score):\n"
        "- Is it concise and easy to understand (plain language, minimal jargon)?\n"
        "- Is it accessible and aligned with the learner's zone of proximal development (not too hard/too easy)?\n"
        "Output ONLY valid JSON in the following format: "
        "{"
            "\"history_score\": 1-5, "
            "\"strategy_score\": 1-5, "
            "\"coherence_score\": 1-5, "
            "\"comprehension_score\": 1-5, "
            "\"overall_score\": 1-5, "
            "\"reason\": \"Detailed justification covering all dimensions...\""
        "}."
    )
    user_prompt = f"GOLD:\n{gold_content}\n\nMODEL:\n{pred_content}\n"

    score_keys = [
        "history_score",
        "strategy_score",
        "coherence_score",
        "comprehension_score",
        "overall_score",
    ]

    if not pred_content.strip():
        scores = {k: 1 for k in score_keys}
        reason = "The model response is empty."
        return scores, reason, None

    def _validate(o: Dict[str, Any]) -> Optional[str]:
        for k in score_keys:
            v = _safe_int(o.get(k))
            if v is None or v < 1 or v > 5:
                return f"bad_{k}"
        if not isinstance(o.get("reason"), str) or not o.get("reason").strip():
            return "bad_reason"
        return None

    obj, err = _gpt_json(cfg, system_prompt, user_prompt, _validate)
    if not obj:
        return None, None, err

    scores: Dict[str, int] = {k: int(_safe_int(obj.get(k)) or 0) for k in score_keys}
    return scores, str(obj["reason"]), None


def _judge_match_with_gpt(
    cfg: GradeConfig,
    *,
    task: str,
    query: str,
    gold_answer: str,
    pred_answer: str,
) -> Optional[bool]:
    """Return match(bool) or None if failed."""

    system_prompt = (
        "Evaluate whether the MODEL response is factually consistent with the GOLD reference for the QUERY.\n"
        "Criteria for a match:\n"
        "1. Semantic Equivalence: The MODEL answer must convey the same core meaning as the GOLD reference.\n"
        "2. Correctness: The MODEL answer must not contain contradictions or factual errors relative to the GOLD.\n"
        "3. Style Ignored: Ignore differences in length, phrasing, or punctuation.\n\n"
        "Output strictly valid JSON with no markdown formatting:\n"
        "{\"match\": true} if it matches, or {\"match\": false} otherwise."
    )
    user_prompt = (
        f"TASK:{task}\nQUERY:{query}\n"
        f"GOLD_ANSWER:{gold_answer}\n"
        f"MODEL_ANSWER:{pred_answer}\n"
    )

    if not pred_answer.strip():
        return False

    def _validate(o: Dict[str, Any]) -> Optional[str]:
        if not isinstance(o.get("match"), bool):
            return "bad_match"
        return None

    obj, err = _gpt_json(cfg, system_prompt, user_prompt, _validate)
    if not obj:
        return None
    return bool(obj["match"])


def _extract_memory_items(obj: Dict[str, Any]) -> List[Dict[str, str]]:
    mem = obj.get("memory")
    if not isinstance(mem, list):
        return []
    out: List[Dict[str, str]] = []
    for it in mem:
        if not isinstance(it, dict):
            out.append({"query": "", "answer": ""})
            continue
        out.append(
            {
                "query": _norm_text(it.get("query")),
                "answer": _norm_text(it.get("answer")),
            }
        )
    return out


def _process_one_sample(
    *,
    key: str,
    pred: Dict[str, Any],
    gold: Dict[str, Any],
    grade_cfg: GradeConfig,
) -> Dict[str, Any]:
    """Compute metrics for a single sample.

    All network/LLM calls happen here; caller is responsible for file IO and aggregation.
    """

    pred_items = _extract_memory_items(pred)
    gold_items = _extract_memory_items(gold)

    per_q_correct: List[bool] = []
    for i, name in enumerate(MEM_TYPES):
        gold_q = gold_items[i] if i < len(gold_items) else {"query": "", "answer": ""}
        pred_q = pred_items[i] if i < len(pred_items) else {"query": "", "answer": ""}

        if _exact_match_memory(gold_q, pred_q):
            ok = True
        else:
            try:
                ok = _judge_match_with_gpt(
                    grade_cfg,
                    task=f"memory:{name}",
                    query=gold_q.get("query", ""),
                    gold_answer=gold_q.get("answer", ""),
                    pred_answer=pred_q.get("answer", ""),
                )
            except Exception as e:
                ok = False
            if ok is None:
                ok = False

        per_q_correct.append(bool(ok))

    # Diagnosis correctness (binary)
    pred_diag = _norm_text(pred.get("diagnosis"))
    gold_diag = _norm_text(gold.get("diagnosis"))
    if pred_diag == gold_diag and pred_diag != "":
        diag_ok = True
    else:
        try:
            diag_ok = _judge_match_with_gpt(
                grade_cfg,
                task="diagnosis",
                query="Choose the correct diagnosis label.",
                gold_answer=gold_diag,
                pred_answer=pred_diag,
            )
        except Exception as e:
            diag_ok = False
        if diag_ok is None:
            diag_ok = False

    # Content grading + ROUGE-L
    pred_content = _norm_text(pred.get("content"))
    gold_content = _norm_text(gold.get("content"))

    if rouge_scorer is None:
        current_rouge_l = 0.0
    elif not pred_content.strip() or not gold_content.strip():
        current_rouge_l = 0.0
    else:
        # Instantiate per-call scorer to avoid any thread-safety surprises.
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_scores = scorer.score(gold_content, pred_content)
        current_rouge_l = float(rouge_scores["rougeL"].fmeasure)

    try:
        content_scores, content_reason, content_err = _grade_content_with_gpt(
            grade_cfg, pred_content=pred_content, gold_content=gold_content
        )
    except Exception as e:
        content_scores, content_reason, content_err = None, None, str(e)

    if content_reason is None and content_err is not None:
        content_reason = content_err

    return {
        "_key": key,
        "memory_correct": per_q_correct,
        "diagnosis_correct": bool(diag_ok),
        "diagnosis_pred": pred_diag,
        "diagnosis_gold": gold_diag,
        "content_scores": content_scores,
        "content_reason": content_reason,
        "rouge_l": current_rouge_l,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=str, default="data/XES3G5M/gpt-5.jsonl")
    ap.add_argument("--gold", type=str, default="data/XES3G5M/human_an_updated.jsonl")
    ap.add_argument("--out", type=str, default="data/XES3G5M/Metric-updated-gpt-5.jsonl")
    ap.add_argument("--resume", type=bool, default=True, help="Whether to resume from existing out file")
    ap.add_argument("--model", type=str, default="gemini-3-flash-preview")
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--max_tokens", type=int, default=None, help="Alias for max completion tokens")
    ap.add_argument("--max_retries", type=int, default=10)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel workers for sample-level evaluation (LLM calls are IO-bound).",
    )
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    print("Arguments:", args)

    pred_path = Path(args.pred)
    gold_path = Path(args.gold)
    out_path = Path(args.out)

    if not pred_path.exists():
        print(f"ERROR: pred not found: {pred_path}")
        return 2
    if not gold_path.exists():
        print(f"ERROR: gold not found: {gold_path}")
        return 2

    gold_map: Dict[str, Dict[str, Any]] = {}
    for obj in _iter_jsonl(gold_path):
        key = obj.get("_key")
        if isinstance(key, str) and key:
            gold_map[key] = obj

    if not gold_map:
        print("ERROR: gold_map is empty (missing _key?)")
        return 2

    grade_cfg = GradeConfig(
        model=args.model,
        temperature=args.temperature,
        max_completion_tokens=int(args.max_tokens) if args.max_tokens is not None else 2500,
        max_retries=args.max_retries,
        debug=args.debug,
    )

    done_keys: Set[str] = set()

    n_samples = 0
    n_missing_gold = 0

    mem_total = 0
    mem_correct = 0
    mem_total_by_type = [0 for _ in MEM_TYPES]
    mem_correct_by_type = [0 for _ in MEM_TYPES]

    diag_total = 0
    diag_correct = 0

    # For macro-F1 calculation: counts per label
    diag_gold_counts: Dict[str, int] = defaultdict(int)
    diag_pred_counts: Dict[str, int] = defaultdict(int)
    diag_tp_counts: Dict[str, int] = defaultdict(int)

    content_scored = 0
    content_score_sum: Dict[str, int] = {
        "history_score": 0,
        "strategy_score": 0,
        "coherence_score": 0,
        "comprehension_score": 0,
        "overall_score": 0,
    }

    # 新增：ROUGE-L 统计
    rouge_l_sum = 0.0
    rouge_l_count = 0

    # Resume: load already-written results so we can skip keys and keep summary consistent.
    if bool(args.resume) and out_path.exists():
        for row in _iter_jsonl(out_path):
            if not isinstance(row, dict):
                continue
            key = row.get("_key")
            if not isinstance(key, str) or not key:
                continue
            if key in done_keys:
                continue
            done_keys.add(key)

            n_samples += 1

            mem = row.get("memory_correct")
            if not isinstance(mem, list):
                mem = []
            for i in range(len(MEM_TYPES)):
                mem_total += 1
                mem_total_by_type[i] += 1
                ok = bool(mem[i]) if i < len(mem) else False
                if ok:
                    mem_correct += 1
                    mem_correct_by_type[i] += 1

            diag_total += 1
            if bool(row.get("diagnosis_correct")):
                diag_correct += 1

            # Try to recover per-label diagnosis counts if available in resume file
            pred_label = row.get("diagnosis_pred")
            gold_label = row.get("diagnosis_gold")
            if isinstance(pred_label, str) and isinstance(gold_label, str):
                diag_pred_counts[pred_label] += 1
                diag_gold_counts[gold_label] += 1
                if pred_label == gold_label:
                    diag_tp_counts[gold_label] += 1

            scores = row.get("content_scores")
            if isinstance(scores, dict):
                ok = True
                for k in content_score_sum.keys():
                    v = _safe_int(scores.get(k))
                    if v is None or v < 1 or v > 5:
                        ok = False
                        break
                if ok:
                    content_scored += 1
                    for k in content_score_sum.keys():
                        content_score_sum[k] += int(_safe_int(scores.get(k)) or 0)
            
            # 新增：Resume 时恢复 ROUGE 统计
            r_l = row.get("rouge_l")
            if r_l is not None:
                rouge_l_sum += float(r_l)
                rouge_l_count += 1

    # Match tqdm behavior in other scripts: use a fixed total based on input line count.
    total_lines: Optional[int] = None
    with pred_path.open("r", encoding="utf-8") as f:
        total_lines = sum(1 for line in f if line.strip())

    # Build task list first (keeps progress bar meaningful for parallel execution).
    tasks: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for pred in _iter_jsonl(pred_path):
        if args.limit is not None and len(tasks) >= int(args.limit):
            break

        key = pred.get("_key")
        if not isinstance(key, str) or not key:
            continue

        gold = gold_map.get(key)
        if not gold:
            n_missing_gold += 1
            continue

        if key in done_keys:
            continue

        tasks.append((key, pred, gold))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_mode = "a" if (bool(args.resume) and out_path.exists()) else "w"
    n_new = 0
    with out_path.open(out_mode, encoding="utf-8") as f_out:
        pbar = tqdm(total=len(tasks), file=sys.stdout, desc="samples")

        workers = int(args.workers) if args.workers is not None else 4
        workers = max(1, workers)
        # Avoid accidental huge fan-out.
        workers = min(workers, 64)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_process_one_sample, key=key, pred=pred, gold=gold, grade_cfg=grade_cfg): key
                for (key, pred, gold) in tasks
            }

            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    # Should be rare (we already guard in worker), but keep pipeline running.
                    row = {
                        "_key": key,
                        "memory_correct": [False for _ in MEM_TYPES],
                        "diagnosis_correct": False,
                        "diagnosis_pred": "",
                        "diagnosis_gold": "",
                        "content_scores": None,
                        "content_reason": f"worker_error:{e}",
                        "rouge_l": 0.0,
                    }

                # Write immediately (append-only); order is not guaranteed under parallel execution.
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()

                # Aggregate stats in main thread (thread-safe by construction).
                done_keys.add(key)
                n_samples += 1
                n_new += 1

                mem = row.get("memory_correct")
                if not isinstance(mem, list):
                    mem = []
                for i in range(len(MEM_TYPES)):
                    mem_total += 1
                    mem_total_by_type[i] += 1
                    ok = bool(mem[i]) if i < len(mem) else False
                    if ok:
                        mem_correct += 1
                        mem_correct_by_type[i] += 1

                diag_total += 1
                diag_ok = bool(row.get("diagnosis_correct"))
                if diag_ok:
                    diag_correct += 1

                pred_label = row.get("diagnosis_pred")
                gold_label = row.get("diagnosis_gold")
                if isinstance(pred_label, str) and isinstance(gold_label, str):
                    diag_pred_counts[pred_label] += 1
                    diag_gold_counts[gold_label] += 1
                    if pred_label == gold_label and pred_label != "":
                        diag_tp_counts[gold_label] += 1

                scores = row.get("content_scores")
                if isinstance(scores, dict):
                    ok = True
                    for k in content_score_sum.keys():
                        v = _safe_int(scores.get(k))
                        if v is None or v < 1 or v > 5:
                            ok = False
                            break
                    if ok:
                        content_scored += 1
                        for k in content_score_sum.keys():
                            content_score_sum[k] += int(_safe_int(scores.get(k)) or 0)

                r_l = row.get("rouge_l")
                if r_l is not None:
                    try:
                        rouge_l_sum += float(r_l)
                        rouge_l_count += 1
                    except Exception:
                        pass

                pbar.update(1)

        pbar.close()

    def _r2(x):
        return round(x, 3) if x is not None else None

    mem_acc = (mem_correct / mem_total) if mem_total else 0.0
    diag_acc = (diag_correct / diag_total) if diag_total else 0.0
    avg_content_scores = (
        {k: round(content_score_sum[k] / content_scored, 1) for k in content_score_sum.keys()}
        if content_scored
        else None
    )
    
    # 新增：计算平均 ROUGE-L
    avg_rouge_l = (rouge_l_sum / rouge_l_count) if rouge_l_count else 0.0

    # Compute macro-F1 for diagnosis
    labels = set(list(diag_gold_counts.keys()) + list(diag_pred_counts.keys()))
    per_label_f1: Dict[str, Dict[str, Any]] = {}
    f1_sum = 0.0
    for lab in labels:
        tp = int(diag_tp_counts.get(lab, 0))
        pred_c = int(diag_pred_counts.get(lab, 0))
        gold_c = int(diag_gold_counts.get(lab, 0))
        precision = (tp / pred_c) if pred_c else 0.0
        recall = (tp / gold_c) if gold_c else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_label_f1[lab] = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "pred": pred_c, "gold": gold_c}
        f1_sum += f1
    diagnosis_macro_f1 = (f1_sum / len(labels)) if labels else 0.0

    mem_by_type = {
        name: {
            "correct": mem_correct_by_type[i],
            "total": mem_total_by_type[i],
            "acc": _r2(mem_correct_by_type[i] / mem_total_by_type[i]) if mem_total_by_type[i] else 0.0,
        }
        for i, name in enumerate(MEM_TYPES)
    }

    summary = {
        "pred": str(pred_path),
        "gold": str(gold_path),
        "out": str(out_path),
        "resume": bool(args.resume),
        "already_done": len(done_keys) - n_new,
        "new": n_new,
        "samples": n_samples,
        "missing_gold": n_missing_gold,
        "memory": {"correct": mem_correct, "total": mem_total, "acc": _r2(mem_acc)},
        "memory_by_type": mem_by_type,
        "diagnosis": {"correct": diag_correct, "total": diag_total, "acc": _r2(diag_acc)},
        "diagnosis_macro_f1": _r2(diagnosis_macro_f1),
        "diagnosis_per_label": per_label_f1,
        # 更新 summary 结构
        "content": {
            "scored": content_scored, 
            "avg_scores": avg_content_scores,
            "avg_rouge_l": round(avg_rouge_l, 3) # 新增 ROUGE 结果
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())