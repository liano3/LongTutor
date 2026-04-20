import json
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from openai_helper import _parse_ts, _iter_jsonl

# def _concept_segments(concepts: Optional[List[str]]) -> List[str]:
#     """Extract concept segments, deduplicate while preserving order and return a list."""
#     if not concepts:
#         return []
#     seen = set()
#     segs: List[str] = []
#     for c in concepts:
#         if not c:
#             continue
#         # concepts like: "拓展思维----几何模块----直线型----几何思想与方法---- 几何思想平移"
#         for part in str(c).split("----")[1:]:
#             p = part.strip()
#             if p and p not in seen:
#                 seen.add(p)
#                 segs.append(p)
#     return segs

def _concept_segments(concepts: Optional[List[str]]) -> List[str]:
    return concepts


def _render_qinfo_str(qinfo: dict, item: dict) -> str:
    """Render question info string containing: content, options (as string), concepts (as string), timestamp, response."""
    parts: List[str] = []
    if not qinfo:
        qinfo = {}
    parts.append(f"[{item.get('question', '')}]")
    # 题型
    qtype = qinfo.get("type")
    # 内容
    content = qinfo.get("content")
    if content:
        parts.append(f"{qtype}: {content}")
    # 选项
    options = qinfo.get("options")
    if options:
        opts_list = [f"{k}: {v}" for k, v in options.items()]
        opts = "; ".join(opts_list)
        parts.append(f"{opts}")
    # 考察知识点
    concepts = qinfo.get("concepts")
    cps = _concept_segments(concepts)
    if cps:
        cps = ", ".join(cps)
    parts.append(f"知识点: {cps}")

    ts = item.get("timestamp")
    if ts:
        parts.append(f"时间: {ts}")
    resp = item.get("response")
    if resp == 1:
        resp = "正确"
    elif resp == 0:
        resp = "错误"
    parts.append(f"结果: {resp}")

    return "\n".join(parts)


def load_questions_map(questions_jsonl: Path) -> Dict[str, dict]:
    qmap: Dict[str, dict] = {}
    for obj in _iter_jsonl(questions_jsonl):
        qid = str(obj.get("id"))
        info = obj.get("info") or {}
        qmap[qid] = info
    return qmap


def compute_global_error_rates(sequences_jsonl: Path) -> Dict[str, float]:
    totals: Dict[str, int] = defaultdict(int)
    wrongs: Dict[str, int] = defaultdict(int)
    for obj in _iter_jsonl(sequences_jsonl):
        seq = obj.get("sequence") or []
        for it in seq:
            qid = str(it.get("question"))
            r = int(it.get("response"))
            totals[qid] += 1
            if r == 0:
                wrongs[qid] += 1

    rates: Dict[str, float] = {}
    for qid, total in totals.items():
        if total <= 0:
            continue
        rates[qid] = wrongs[qid] / total
    return rates


def build_history_features(
    sequences_jsonl: Path,
    questions_map: Dict[str, dict],
    global_error_rate: Dict[str, float],
    output_jsonl: Path,
    recent_k: int = 20,
) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("w", encoding="utf-8") as out:
        for obj in _iter_jsonl(sequences_jsonl):
            uid = str(obj.get("uid"))
            seq = obj.get("sequence") or []
            if not seq:
                continue

            # sequence 已按时间升序；取最后一题作为当前
            cur_item = seq[-1]
            qid = str(cur_item.get("question"))
            resp = int(cur_item.get("response"))
            ts = _parse_ts(cur_item.get("timestamp"))

            qinfo = questions_map.get(qid, {})
            concepts = qinfo.get("concepts")
            cur_segs = _concept_segments(concepts)
            cur_segs_set = set(cur_segs)

            # render current question info string
            cur_qinfo_str = _render_qinfo_str(qinfo, cur_item)

            history_items = seq[:-1]

            # recent accuracy: 最靠近当前的最后 K 条历史
            k = int(recent_k)
            recent_vals = [int(it.get("response")) for it in history_items[-k:]] if k > 0 else []
            recent_acc = (sum(1 for v in recent_vals if v == 1) / len(recent_vals)) if recent_vals else 0.0

            # overall accuracy: 所有历史题目的正确率
            overall_vals = [int(it.get("response")) for it in history_items]
            overall_acc = (sum(1 for v in overall_vals if v == 1) / len(overall_vals)) if overall_vals else 0.0

            # history_info: list of rendered question_info strings
            history_info: List[str] = []

            # related concept stats
            related_history: List[str] = []
            related_total = 0
            related_correct = 0
            last_related_correct_ts = None
            last_related_correct_qinfo = None
            for it in history_items:
                # build history_info entry
                h_qid = str(it.get("question"))
                h_info = questions_map.get(h_qid, {})
                hist_str = _render_qinfo_str(h_info, it)
                history_info.append(hist_str)

                # related concept processing
                h_segs = _concept_segments(h_info.get("concepts"))
                if not h_segs:
                    continue
                if not cur_segs_set.intersection(h_segs):
                    continue
                related_total += 1
                # 保存相关题目的渲染信息到列表
                related_history.append(hist_str)
                h_resp = int(it.get("response"))
                if h_resp == 1:
                    related_correct += 1
                    h_ts = _parse_ts(it.get("timestamp"))
                    if h_ts is not None and (last_related_correct_ts is None or h_ts >= last_related_correct_ts):
                        last_related_correct_ts = h_ts
                        last_related_correct_qinfo = _render_qinfo_str(h_info, it)

            related_acc = (related_correct / related_total) if related_total > 0 else 0.0
            if ts is not None and last_related_correct_ts is not None:
                delta_sec = (ts - last_related_correct_ts).total_seconds()
                if delta_sec < 0:
                    delta_sec = 0.0
                last_correct_interval_days = int(delta_sec // 86400)
            else:
                last_correct_interval_days = None

            q_global_err = global_error_rate.get(qid)

            def _r2(x):
                return round(x, 2) if x is not None else None

            out_obj = {
                "uid": uid,
                "question_info": cur_qinfo_str,
                "history_info": history_info,
                "related_history": related_history,
                "features": {
                    "overall_acc": _r2(overall_acc),
                    "related_concept_acc": _r2(related_acc),
                    "related_concept_count": related_total,
                    "related_last_correct_interval_days": last_correct_interval_days,
                    "related_last_correct_question_info": last_related_correct_qinfo,
                    "recent_acc": _r2(recent_acc),
                    "recent_count": len(recent_vals),
                    "cur_question_error_rate": _r2(q_global_err),
                },
            }
            print(f"{related_total}")
            out.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
from pathlib import Path

def plot_diagnosis_and_acc(human_an_jsonl: Path, features_jsonl: Path, output_fig: Path) -> None:
    """
    Layout: ACL Single Column (7 inch width).
    Technique: Adjust Y-limits to create space INSIDE the axes for the legend, 
               visually "lowering" the pie chart without pushing the title up.
    """
    # ================= 1. Data Loading =================
    diagnoses = []
    uids = []
    # 假设 _iter_jsonl 已定义
    for obj in _iter_jsonl(human_an_jsonl):
        diag = obj.get("diagnosis")
        if diag: diagnoses.append(diag)
        key = obj.get("_key") or obj.get("uid")
        if key and isinstance(key, str) and "||" in key:
            uids.append(key.split("||")[0])
        elif key:
            uids.append(str(key))

    acc_map = {}
    for obj in _iter_jsonl(features_jsonl):
        uid = str(obj.get("uid"))
        feat = obj.get("features", {})
        acc = feat.get("overall_acc") if isinstance(feat, dict) else obj.get("overall_acc")
        if acc is not None: acc_map[uid] = float(acc)

    annotated_accs = [acc_map[uid] for uid in uids if uid in acc_map]

    # ================= 2. Plotting Configuration =================
    sns.set_theme(style="ticks", context="paper", font_scale=1.0)
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 画布大小
    fig, (ax1, ax2) = plt.subplots(
        1, 2, 
        figsize=(7, 3.2), # 高度适中
        dpi=300,
        gridspec_kw={'wspace': 0.2, 'width_ratios': [1, 1.3]} 
    )

    # ---------------- [Left] Diagnosis Distribution ----------------
    diag_counts = Counter(diagnoses)
    sorted_diag = sorted(diag_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, v in sorted_diag]
    sizes = [v for k, v in sorted_diag]
    colors = sns.color_palette("Set2", len(labels))

    def my_autopct(pct):
        return f'{pct:.1f}%' if pct > 4.0 else ''

    # 绘制饼图
    wedges, texts, autotexts = ax1.pie(
        sizes, 
        labels=None,            
        autopct=my_autopct,     
        startangle=90, 
        colors=colors,
        pctdistance=0.72,
        # radius 稍微改小一点点(0.95)给边缘留点余地
        radius=0.95,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=1.2)
    )

    plt.setp(autotexts, size=8, weight="bold", color="white")
    for i, autotext in enumerate(autotexts):
        if np.mean(colors[i]) > 0.75: 
            autotext.set_color('#333333')

    # [关键步骤 1] 强制设置 Y 轴范围
    # 饼图默认在 y=[-1, 1] 之间。
    # 设置为 [-1.05, 1.6] 意味着：底部贴边，顶部多出 0.6 的空白区域
    ax1.set_ylim(-1.05, 1.6)
    
    # 确保 X 轴也对称，保持饼图是圆的
    ax1.set_xlim(-1.1, 1.1)
    ax1.set_aspect('equal') # 锁定比例

    # [关键步骤 2] 标题正常放置 (pad 保持默认或很小)
    ax1.set_title("Diagnosis Types", fontsize=11, weight='bold', pad=10)

    # [关键步骤 3] 图例放在刚刚创造出来的“顶部空白区”
    ax1.legend(
        wedges, 
        labels,
        loc="upper center", 
        # y=0.96 是相对于新 ylim (1.6) 的位置，刚好在标题下方
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,               
        frameon=False,        
        fontsize=8,
        columnspacing=1.0,    
        handletextpad=0.5     
    )

    # ---------------- [Right] Accuracy Distribution ----------------
    bins = np.linspace(0.2, 1.0, 9) 
    hist_color = "#5D9CEC" 
    
    ax2.hist(annotated_accs, bins=bins, color=hist_color, edgecolor="white", 
             linewidth=1.0, alpha=0.9, zorder=3)

    ax2.set_title("Historical Accuracy", fontsize=11, weight='bold', pad=10)
    ax2.set_xlabel("Accuracy Score", fontsize=10)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.set_xlim(0.2, 1.02) 

    ax2.grid(axis='y', color='#E0E0E0', linestyle='--', linewidth=0.6, alpha=0.6, zorder=0)
    sns.despine(ax=ax2, top=True, right=True)

    # ================= 3. Saving =================
    plt.tight_layout()
    plt.savefig(output_fig, format="pdf", bbox_inches="tight")
    print(f"Paper-ready plot saved to {output_fig}")


if __name__ == "__main__":
    sequences_path = Path("data/MOOCRadar/sequences_long.jsonl")
    questions_path = Path("data/MOOCRadar/questions.jsonl")
    output_path = Path("data/MOOCRadar/history_features_lastq.jsonl")
    recent_k = 10

    questions_map = load_questions_map(questions_path)
    global_err = compute_global_error_rates(sequences_path)

    build_history_features(
        sequences_jsonl=sequences_path,
        questions_map=questions_map,
        global_error_rate=global_err,
        output_jsonl=output_path,
        recent_k=recent_k,
    )

    # plot_diagnosis_and_acc(
    #     human_an_jsonl=Path("data/XES3G5M/pipeline_an.jsonl"),
    #     features_jsonl=Path("data/XES3G5M/history_features_lastq.jsonl"),
    #     output_fig=Path("data/XES3G5M/diagnosis_related_acc_distribution.pdf"),
    # )
