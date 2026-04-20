import json
import csv
import datetime
import ast
from pathlib import Path
from typing import Union, Any
from openai_helper import _parse_ts
from sklearn.metrics import cohen_kappa_score

def json_to_jsonl(input_path: Union[str, Path], output_path: Union[str, Path]) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    with input_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    with output_path.open('w', encoding='utf-8') as out:
        for qid, obj in data.items():
            info = dict(obj)
            if 'kc_routes' in info:
                info['concepts'] = info.pop('kc_routes')
            out_obj = {'id': qid, 'info': info}
            out.write(json.dumps(out_obj, ensure_ascii=False) + '\n')
    return output_path

def process_test_quelevel(csv_path: Union[str, Path], output_jsonl: Union[str, Path]) -> Path:
    csv_path = Path(csv_path)
    output_jsonl = Path(output_jsonl)

    with csv_path.open('r', encoding='utf-8') as f, output_jsonl.open('w', encoding='utf-8') as out:
        reader = csv.DictReader(f)
        for row in reader:
            uid = row.get('uid')
            questions = [s.strip() for s in row.get('questions', '').split(',') if s.strip()]
            responses = [s.strip() for s in row.get('responses', '').split(',') if s.strip()]
            timestamps = [s.strip() for s in row.get('timestamps', '').split(',') if s.strip()]

            n = min(len(questions), len(responses), len(timestamps))
            seq = []
            for i in range(n):
                q = questions[i]
                r = responses[i]
                t_raw = timestamps[i]
                t_ms = int(t_raw)
                dt = datetime.datetime.fromtimestamp(t_ms / 1000.0, datetime.timezone.utc)
                t_iso = dt.isoformat()
                r_val = int(r)

                seq.append({'question': q, 'response': r_val, 'timestamp': t_iso.split('+')[0]} if t_iso else None)
            out_obj = {'uid': uid, 'sequence': seq}
            out.write(json.dumps(out_obj, ensure_ascii=False) + '\n')

    return output_jsonl


def process_moocradar_problem_jsonl(input_path: Union[str, Path], output_path: Union[str, Path]) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    with input_path.open('r', encoding='utf-8') as f, output_path.open('w', encoding='utf-8') as out:
        for line in f:
            line = line.strip()
            obj = json.loads(line)
            problem_id = obj.get('problem_id')
            detail_raw = obj.get('detail')
            parsed_detail = ast.literal_eval(detail_raw)

            typetext = parsed_detail.get('typetext')
            content = parsed_detail.get('content')
            option = parsed_detail.get('option')
            answer = parsed_detail.get('answer')

            out_obj = {
                'id': problem_id,
                'info': {
                    'type': typetext,
                    'content': content,
                    'options': option,
                    'answer': answer,
                    'concepts': obj.get('concepts')
                }
            }
            out.write(json.dumps(out_obj, ensure_ascii=False) + '\n')

    return output_path


def process_student_problem_fine_json(input_path: Union[str, Path], output_path: Union[str, Path]) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    with input_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    with output_path.open('w', encoding='utf-8') as out:
        for entry in data:
            seq = entry.get('seq')
            first = seq[0]
            user_id = first.get('user_id')

            # build sequence items
            out_seq = []
            for it in seq:
                item = {}
                item['question'] = it.get('problem_id')
                item['response'] = it.get('is_correct')
                item['timestamp'] = it.get('submit_time')
                out_seq.append(item)
            # 按时间排序
            out_seq.sort(key=lambda x: x['timestamp'])
            out_obj = {'uid': user_id, 'sequence': out_seq}
            out.write(json.dumps(out_obj, ensure_ascii=False) + '\n')

    return output_path

def filter_long_sequences(input_path: Union[str, Path], output_path: Union[str, Path], min_length: int = 200, time_span: int = 10) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    def _is_wrong(item):
        v = item.get('response')
        return int(v) == 0

    with input_path.open('r', encoding='utf-8') as f, output_path.open('w', encoding='utf-8') as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            seq = obj.get('sequence', [])
            if not isinstance(seq, list) or len(seq) < min_length:
                continue

            # find the last wrong response (response == 0)
            last_wrong_idx = -1
            for idx in range(len(seq) - 1, -1, -1):
                if _is_wrong(seq[idx]):
                    last_wrong_idx = idx
                    break

            if last_wrong_idx == -1:
                # no wrong answer, skip
                continue

            start_idx = last_wrong_idx - (min_length - 1)
            if start_idx < 0:
                # not enough history before the last wrong to form min_length
                continue

            new_seq = seq[start_idx:last_wrong_idx + 1]
            if _compute_time_span(new_seq) < time_span:
                continue

            out_obj = dict(obj)
            out_obj['sequence'] = new_seq
            out.write(json.dumps(out_obj, ensure_ascii=False) + '\n')

    return output_path

def _parse_day(seconds) -> str:
    return int(seconds // 86400)

def _compute_time_span(sequence: list) -> int:
    first_ts = sequence[0].get('timestamp')
    last_ts = sequence[-1].get('timestamp')
    t0 = _parse_ts(first_ts)
    t1 = _parse_ts(last_ts)
    span_sec = (t1 - t0).total_seconds()
    span_days = _parse_day(span_sec)
    return span_days


def compute_sequence_timespans(input_path: Union[str, Path]) -> dict:
    input_path = Path(input_path)

    spans = []
    with input_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            obj = json.loads(line)
            uid = obj.get('uid')
            seq = obj.get('sequence')
            span_days = _compute_time_span(seq)
            if span_days == 0:
                print(f"Warning: zero timespan for uid={uid}")
            spans.append({'uid': uid, 'timespan_days': span_days})

    days = [s['timespan_days'] for s in spans]
    count = len(days)
    avg = sum(days) / count
    
    stats = {
        'count': count,
        'avg': avg,
        'min': min(days),
        'max': max(days)
    }

    return stats

from sklearn.metrics import cohen_kappa_score  # 引入 Kappa 计算函数

def compute_diagnosis_agreement(
    path_a: Union[str, Path],
    path_b: Union[str, Path],
    key_field: str = '_key',
    diag_field: str = 'diagnosis',
) -> dict:

    def _norm(x):
        return str(x).strip().lower()

    def _load_map(path: Union[str, Path]) -> dict:
        m = {}
        p = Path(path)
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                obj = json.loads(line)
                k = obj.get(key_field)
                d = obj.get(diag_field)
                if k is not None and d is not None: # 简单的健壮性检查
                    d = _norm(d)
                    m[k] = d
        return m

    a_map = _load_map(path_a)
    b_map = _load_map(path_b)

    # 取交集，确保只比较两者都标注了的数据
    keys = sorted(list(set(a_map.keys()) & set(b_map.keys())))
    total = len(keys)
    
    matches = 0
    disagreements = []
    
    # 准备 sklearn 需要的两个对齐列表
    y_a = []
    y_b = []

    for k in keys:
        da = a_map.get(k)
        db = b_map.get(k)
        
        y_a.append(da)
        y_b.append(db)
        
        if da == db:
            matches += 1
        else:
            disagreements.append({'_key': k, 'a': da, 'b': db})

    # 计算指标
    if total > 0:
        ratio = (matches / total)
        # 计算 Cohen's Kappa
        kappa = cohen_kappa_score(y_a, y_b)
    else:
        ratio = 0.0
        kappa = 0.0

    res = {
        'agreement_ratio': round(ratio, 4), # Accuracy
        'cohen_kappa': round(kappa, 4),     # Kappa
        'matches': matches,
        'overlap_keys': total,
        'disagreements': disagreements,     # 可以打印出来看看具体哪不一样
    }
    
    # 打印结果
    print(json.dumps({k: v for k, v in res.items() if k != 'disagreements'}, ensure_ascii=False, indent=2))
    print(f"Disagreements count: {len(disagreements)}")
    # 打印一个，按回车继续打印下一个
    for idx, item in enumerate(disagreements):
        print(f"item: {item}")
        if idx < len(disagreements) - 1:
            input("Press Enter to see the next disagreement...")
    
    return res


def compute_diagnosis_draft_agreement(
    path_a: Union[str, Path],
    path_b: Union[str, Path],
    key_field: str = '_key',
    diag_field: str = 'diagnosis',
    draft_field: str = '_draft',
    draft_diag_field: str = 'diagnosis',
    max_lines: Union[None, int] = 100,
    print_disagreements: bool = False,
    max_disagreements_to_print: int = 20,
) -> dict:
    """Compute consistency between A.`diagnosis` and B.`_draft.diagnosis`.

    Input format reference: `data/XES3G5M/pipeline_an_new.jsonl`.
    For each line in A, it expects:
        - a stable key in `key_field` (default: "_key")
        - final diagnosis in `diag_field` (default: "diagnosis")

    For each line in B, it expects:
        - a stable key in `key_field` (default: "_key")
        - draft object in `draft_field` (default: "_draft") containing `draft_diag_field`

    Metrics mirror `compute_diagnosis_agreement`:
      - agreement_ratio (exact match accuracy)
      - cohen_kappa

        Args:
                path_a: jsonl A file path.
                path_b: jsonl B file path.
                max_lines: If set (default 100), only read the first N lines from each jsonl.
    """

    def _norm(x: Any) -> str:
        return str(x).strip().lower()

    def _load_a_map() -> tuple[dict, int]:
        m: dict = {}
        lines_seen_local = 0
        p = Path(path_a)
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                if max_lines is not None and lines_seen_local >= int(max_lines):
                    break
                lines_seen_local += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                k = obj.get(key_field)
                d = obj.get(diag_field)
                if k is None or d is None:
                    continue
                m[k] = _norm(d)
        return m, lines_seen_local

    def _load_b_draft_map() -> tuple[dict, int]:
        m: dict = {}
        lines_seen_local = 0
        p = Path(path_b)
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                if max_lines is not None and lines_seen_local >= int(max_lines):
                    break
                lines_seen_local += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                k = obj.get(key_field)
                draft = obj.get(draft_field)
                dd = draft.get(draft_diag_field) if isinstance(draft, dict) else None
                if k is None or dd is None:
                    continue
                m[k] = _norm(dd)
        return m, lines_seen_local

    a_map, a_lines_seen = _load_a_map()
    b_map, b_lines_seen = _load_b_draft_map()

    keys = sorted(list(set(a_map.keys()) & set(b_map.keys())))
    total = len(keys)

    matches = 0
    disagreements: list[dict] = []

    y_a: list[str] = []
    y_b: list[str] = []

    for k in keys:
        da = a_map.get(k)
        db = b_map.get(k)
        y_a.append(da)
        y_b.append(db)
        if da == db:
            matches += 1
        else:
            disagreements.append({'_key': k, 'diagnosis': da, 'draft_diagnosis': db})

    if total > 0:
        ratio = (matches / total)
        kappa = cohen_kappa_score(y_a, y_b)
    else:
        ratio = 0.0
        kappa = 0.0

    res = {
        'agreement_ratio': round(float(ratio), 4),
        'cohen_kappa': round(float(kappa), 4),
        'matches': matches,
        'overlap_keys': total,
        'a_lines_seen': a_lines_seen,
        'b_lines_seen': b_lines_seen,
        'max_lines': int(max_lines) if max_lines is not None else None,
        'disagreements': disagreements,
    }

    print(json.dumps({k: v for k, v in res.items() if k != 'disagreements'}, ensure_ascii=False, indent=2))
    if print_disagreements and disagreements:
        print(f"Disagreements count: {len(disagreements)}")
        for item in disagreements[: int(max_disagreements_to_print)]:
            print(f"item: {item}")
        if len(disagreements) > int(max_disagreements_to_print):
            print(f"... ({len(disagreements) - int(max_disagreements_to_print)} more)")

    return res


def compute_content_scores_agreement(
    path_a: Union[str, Path],
    path_b: Union[str, Path],
    key_field: str = '_key',
    score_field: str = 'content_scores',
    dims: Union[None, list[str]] = None,
    default_dim: str = 'overall_score',
    sample_size: int = 50,
    seed: Union[None, int] = 42,
) -> dict:
    """Compute consistency metrics for `content_scores` between two jsonl files.

    Input file format is expected to be one-JSON-object-per-line, similar to
    `Metric-GLM-4.6.jsonl`, containing `key_field` and `score_field`.

    If `dims` is provided, compute correlations for each specified dimension.
    If `dims` is None, it will compute all sub-dimensions that appear in
    `content_scores` across the overlapping keys (union of dimension names).
    If `content_scores` is not a dict, it falls back to `default_dim`.
    """

    try:
        from scipy.stats import pearsonr, kendalltau
    except ImportError as e:
        raise ImportError(
            "scipy is required for Pearson/Kendall metrics. Install via `pip install scipy`."
        ) from e

    def _to_float(x):
        if x is None:
            return None
        if isinstance(x, bool):
            return float(int(x))
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, str):
            s = x.strip()
            if not s:
                return None
            try:
                return float(s)
            except ValueError:
                return None
        return None

    def _load_scores(path: Union[str, Path]) -> dict:
        p = Path(path)
        m: dict = {}
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = obj.get(key_field)
                scores = obj.get(score_field)
                if k is None or scores is None:
                    continue
                m[k] = scores
        return m

    a_map = _load_scores(path_a)
    b_map = _load_scores(path_b)

    keys_all = sorted(list(set(a_map.keys()) & set(b_map.keys())))

    # Randomly sample keys for correlation computation
    if sample_size is not None and int(sample_size) > 0 and len(keys_all) > int(sample_size):
        import random

        rng = random.Random(seed) if seed is not None else random
        keys = sorted(rng.sample(keys_all, int(sample_size)))
    else:
        keys = keys_all

    # Decide dimensions
    if dims is None:
        dim_set: set[str] = set()
        for k in keys:
            sa = a_map.get(k)
            sb = b_map.get(k)
            if isinstance(sa, dict):
                dim_set.update(sa.keys())
            if isinstance(sb, dict):
                dim_set.update(sb.keys())
        dims = sorted(dim_set) if dim_set else [default_dim]

    results: dict = {
        'overlap_keys_total': len(keys_all),
        'sampled_keys': len(keys),
        'sample_size': int(sample_size) if sample_size is not None else None,
        'seed': seed,
        'dims': {},
    }

    for dim in dims:
        xs = []
        ys = []
        skipped = 0

        for k in keys:
            sa = a_map.get(k)
            sb = b_map.get(k)

            va = None
            vb = None
            if isinstance(sa, dict):
                va = _to_float(sa.get(dim))
            else:
                # If content_scores is not a dict, treat it as scalar
                va = _to_float(sa)

            if isinstance(sb, dict):
                vb = _to_float(sb.get(dim))
            else:
                vb = _to_float(sb)

            if va is None or vb is None:
                skipped += 1
                continue
            xs.append(va)
            ys.append(vb)

        n = len(xs)
        if n < 2:
            dim_res = {
                'n': n,
                'skipped': skipped,
                'pearson_r': None,
                'pearson_p': None,
                'kendall_tau': None,
                'kendall_p': None,
            }
        else:
            pr, pp = pearsonr(xs, ys)
            kt, kp = kendalltau(xs, ys)
            dim_res = {
                'n': n,
                'skipped': skipped,
                'pearson_r': float(pr) if pr == pr else None,
                'pearson_p': float(pp) if pp == pp else None,
                'kendall_tau': float(kt) if kt == kt else None,
                'kendall_p': float(kp) if kp == kp else None,
            }

        results['dims'][dim] = dim_res

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def override_jsonl_fields_by_key(
    path_a: Union[str, Path],
    path_b: Union[str, Path],
    output_path: Union[str, Path],
    fields_to_override: Union[list[str], str],
    key_field: str = '_key',
    only_override_when_present_in_b: bool = True,
) -> dict:
    """Override selected fields in jsonl A with values from jsonl B, matched by `key_field`.

    This is useful for patching/refreshing specific annotations or metric fields.
    File format reference: `data/XES3G5M/pipeline_an.jsonl` (one JSON object per line).

    Args:
        path_a: Base jsonl.
        path_b: Patch jsonl; for the same `_key`, its field values overwrite A.
        output_path: Output jsonl path.
        fields_to_override: List of field names (top-level) or dotted paths
            (e.g. "content_scores.overall_score"). If a single string is given,
            it will be split by comma.
        key_field: The identifier field, default "_key".
        only_override_when_present_in_b: If True, only override a field when B
            actually contains that field/path. If False, missing paths in B will
            overwrite A with None.

    Returns:
        A stats dict including counts of matched/updated records.
    """

    path_a = Path(path_a)
    path_b = Path(path_b)
    output_path = Path(output_path)

    if isinstance(fields_to_override, str):
        fields = [s.strip() for s in fields_to_override.split(',') if s.strip()]
    else:
        fields = [str(s).strip() for s in fields_to_override if str(s).strip()]

    def _split_path(p: str) -> list[str]:
        return [seg for seg in p.split('.') if seg]

    def _has_path(obj: Any, p: str) -> bool:
        cur = obj
        for seg in _split_path(p):
            if not isinstance(cur, dict) or seg not in cur:
                return False
            cur = cur[seg]
        return True

    def _get_path(obj: Any, p: str) -> Any:
        cur = obj
        for seg in _split_path(p):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(seg)
        return cur

    def _set_path(obj: dict, p: str, value: Any) -> None:
        segs = _split_path(p)
        if not segs:
            return
        cur: dict = obj
        for seg in segs[:-1]:
            nxt = cur.get(seg)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[seg] = nxt
            cur = nxt
        cur[segs[-1]] = value

    # Load B into map for fast lookup
    b_map: dict = {}
    b_total = 0
    b_bad = 0
    with path_b.open('r', encoding='utf-8') as fb:
        for line in fb:
            line = line.strip()
            if not line:
                continue
            b_total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                b_bad += 1
                continue
            if not isinstance(obj, dict):
                continue
            k = obj.get(key_field)
            if k is None:
                continue
            b_map[k] = obj

    # Stream A and write updated objects
    a_total = 0
    a_bad = 0
    matched = 0
    updated_records = 0
    updated_fields = 0

    with path_a.open('r', encoding='utf-8') as fa, output_path.open('w', encoding='utf-8') as out:
        for line in fa:
            line = line.strip()
            if not line:
                continue
            a_total += 1
            try:
                obj_a = json.loads(line)
            except json.JSONDecodeError:
                a_bad += 1
                continue
            if not isinstance(obj_a, dict):
                continue

            k = obj_a.get(key_field)
            obj_b = b_map.get(k) if k is not None else None
            did_update = False

            if obj_b is not None:
                matched += 1
                for field_path in fields:
                    if only_override_when_present_in_b and not _has_path(obj_b, field_path):
                        continue
                    v = _get_path(obj_b, field_path)
                    _set_path(obj_a, field_path, v)
                    updated_fields += 1
                    did_update = True

            if did_update:
                updated_records += 1

            out.write(json.dumps(obj_a, ensure_ascii=False) + '\n')

    stats = {
        'a_total_lines': a_total,
        'a_bad_json_lines_skipped': a_bad,
        'b_total_lines': b_total,
        'b_bad_json_lines_skipped': b_bad,
        'b_keys_loaded': len(b_map),
        'matched_records': matched,
        'updated_records': updated_records,
        'updated_fields_total': updated_fields,
        'output_path': str(output_path),
        'fields_to_override': fields,
        'key_field': key_field,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats

if __name__ == '__main__':
    # json_to_jsonl('data/XES3G5M/questions.json', 'data/XES3G5M/questions.jsonl')
    # process_test_quelevel('data/XES3G5M/test_quelevel.csv', 'data/XES3G5M/sequences.jsonl')
    # process_moocradar_problem_jsonl('data/MOOCRadar/problem.jsonl', 'data/MOOCRadar/questions.jsonl')
    # process_student_problem_fine_json('data/MOOCRadar/raw/student-problem-fine.json', 'data/MOOCRadar/sequences.jsonl')
    filter_long_sequences('data/MOOCRadar/sequences.jsonl', 'data/MOOCRadar/sequences_long.jsonl', min_length=100, time_span=7)
    # filter_long_sequences('data/XES3G5M/sequences.jsonl', 'data/XES3G5M/sequences_long.jsonl', min_length=200, time_span=7)
    # print(compute_sequence_timespans('data/MOOCRadar/sequences_long.jsonl'))
    # print(compute_sequence_timespans('data/XES3G5M/sequences_long.jsonl'))

    # compute_diagnosis_agreement('data/XES3G5M/human_an_updated.jsonl', 'data/XES3G5M/pipeline_an_flip.jsonl')
    # Example:
    # compute_content_scores_agreement(
    #     'data/XES3G5M/Metric-Qwen3-32B.jsonl',
    #     'data/XES3G5M/Metric-Qwen3-32B-gpt.jsonl',
    # )
    # compute_diagnosis_draft_agreement(
    #     'data/XES3G5M/human_an_updated.jsonl',
    #     'data/XES3G5M/human_an_updated.jsonl',
    #     print_disagreements=True,
    #     max_disagreements_to_print=10,
    # )
    # override_jsonl_fields_by_key(
    #     'data/XES3G5M/human_an_new.jsonl',
    #     'data/XES3G5M/human_an.jsonl',
    #     'data/XES3G5M/human_an_updated.jsonl',
    #     fields_to_override=['memory'],
    # )