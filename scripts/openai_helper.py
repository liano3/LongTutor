import os
import time
import json
from typing import Any, Dict, List, Optional, Iterable
from typing import Callable
from functools import lru_cache
import hashlib
import random
from openai import OpenAI
import datetime
from pathlib import Path

Message = Dict[str, str]
API_KEY = ""
BASE_URL = ""


@lru_cache(maxsize=16)
def _get_openai_client(
    api_key: Optional[str],
    base_url: Optional[str],
    api_key_env: str,
    base_url_env: str,
) -> OpenAI:
    """Return a cached OpenAI client instance.

    Supports multiple credentials/endpoints by caching on
    (api_key, base_url, api_key_env, base_url_env).
    """
    resolved_api_key = (api_key or os.getenv(api_key_env) or API_KEY or "").strip()
    resolved_base_url = (base_url or os.getenv(base_url_env) or BASE_URL or "").strip()
    if not resolved_api_key:
        raise RuntimeError(
            f"请先设置 {api_key_env} 环境变量（或在调用 chat_completion_with_retry 时传入 api_key）"
        )

    kwargs: Dict[str, str] = {"api_key": resolved_api_key}
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    return OpenAI(**kwargs)


def reset_openai_client() -> None:
    """Clear the cached OpenAI client so next call recreates it."""
    try:
        _get_openai_client.cache_clear()
    except Exception:
        # in case the caching mechanism changes, don't break callers
        pass
    
def chat_completion_with_retry(
    messages: List[Message],
    model: str,
    temperature: float = 1.0,
    max_completion_tokens: int = 2500,
    need_json: bool = True,
    max_retries: int = 10,
    backoff: float = 1.5,
    debug: bool = False,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    base_url_env: str = "OPENAI_BASE_URL",
) -> str:
    client = _get_openai_client(api_key, base_url, api_key_env, base_url_env)
    last_err: Optional[Exception] = None
    if debug:
        msg_str = message2str(messages)
        print(f"[DEBUG] Calling OpenAI ChatCompletion with model={model}, temperature={temperature}, max_completion_tokens={max_completion_tokens}")
        print(f"[DEBUG] OpenAI Input: {msg_str}")

    for attempt in range(1, max_retries + 1):
        try:
            if need_json:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                    response_format={"type": "json_object"},
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                )
            res = response.choices[0].message.content
            if debug:
                print(f"[DEBUG] OpenAI response: {res}")
            return res
        except Exception as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            wait = backoff ** attempt if backoff > 1 else backoff * attempt
            print(f"[WARN] OpenAI 调用失败（第 {attempt} 次）: {exc}. {wait:.1f}s 后重试...")
            time.sleep(wait)

    raise RuntimeError(f'OpenAI ChatCompletion failed after {max_retries} attempts: {last_err}')

def build_messages(
    system_prompt: str,
    user_prompt: str,
    history: Optional[List[Message]] = None,
) -> List[Message]:
    messages: List[Message] = []
    messages.append({'role': 'system', 'content': system_prompt})
    if history:
        messages.extend(history)
    messages.append({'role': 'user', 'content': user_prompt})
    return messages

def extract_json(text: str) -> Any:
    # 如果文本是 dict，直接返回
    if isinstance(text, dict):
        return text
    if not text:
        return None
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    json_str = text[start:end+1]
    return json.loads(json_str)

def load_processed_keys(
    out_path: str,
    key_fn: Callable[[dict, Optional[List[dict]]], Optional[str]],
) -> set:
    processed = set()
    if not out_path or not os.path.exists(out_path):
        return processed

    with open(out_path, 'r', encoding='utf-8') as f:
        for line in f:
            obj = extract_json(line.strip())
            key = key_fn(obj)
            processed.add(key)

    return processed

def compute_task_key(sample: Dict[str, Any], persona_name: str) -> str:
    s = json.dumps(sample, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return f"{h}||{persona_name}"

def message2str(messages: List[Dict[str, str]]) -> str:
    if not messages:
        return ""
    lines = []
    for m in messages:
        role = m.get('role', '')
        content = m.get('content', '')
        # Normalize whitespace and trim
        content_str = str(content).strip()
        # Ensure newline characters are preserved in the content block
        content_str = content_str.replace('\r\n', '\n')
        lines.append(f"{role}: {content_str}")
    return "\n".join(lines)

# 从文件中随机选 n 个样本用于测试
def random_test_samples(
    input_path: str,
    output_path: str,
    n: int,
    seed: int = 42
) -> List[Dict[str, Any]]:
    with open(input_path, 'r', encoding='utf-8') as f_in:
        lines = f_in.readlines()
    samples = [extract_json(line.strip()) for line in lines]
    random.seed(seed)
    selected_samples = random.sample(samples, min(n, len(samples)))
    with open(output_path, 'w', encoding='utf-8') as f_out:
        for sample in selected_samples:
            f_out.write(json.dumps(sample, ensure_ascii=False) + '\n')
    return selected_samples

def _parse_ts(s: str) -> datetime.datetime:
    try:
        return datetime.datetime.fromisoformat(s)
    except Exception:
        pass
    # fallback to common format
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.datetime.strptime(s, fmt)
        except Exception:
            continue

def _iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

if __name__ == '__main__':
    pass
