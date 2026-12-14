"""OpenAI-compatible LLM client (dùng thư viện chuẩn urllib, không cần cài thêm package).

Đọc cấu hình từ file .env hoặc biến môi trường:
- LLM_API_KEY
- LLM_BASE_URL (ví dụ: https://api-fit.hcmus.edu.vn/v1)
- LLM_MODEL    (ví dụ: qwen/Qwen-27B)
"""

from __future__ import annotations

import json
import os
import re
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None  # type: ignore[assignment]


def _get_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()

ENV_PATH = Path(__file__).resolve().parent / ".env"


def _strip_inline_comment(value: str) -> str:
    """Loại bỏ comment nội tuyến (# ...) ngoài dấu ngoặc kép/đơn."""
    in_quote: Optional[str] = None
    out: List[str] = []
    for ch in value:
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            out.append(ch)
        elif ch == "#" and in_quote is None:
            break
        else:
            out.append(ch)
    cleaned = "".join(out).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1]
    return cleaned


def load_dotenv(path: Path = ENV_PATH) -> None:
    """Nạp biến từ .env vào os.environ (không ghi đè biến môi trường đã đặt sẵn)."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = _strip_inline_comment(raw_val)
        if key and key not in os.environ:
            os.environ[key] = val


def get_llm_config() -> Dict[str, str]:
    load_dotenv()
    return {
        "api_key": os.environ.get("LLM_API_KEY", "").strip(),
        "base_url": os.environ.get("LLM_BASE_URL", "").strip().rstrip("/"),
        "model": os.environ.get("LLM_MODEL", "").strip(),
    }


def is_llm_configured() -> bool:
    cfg = get_llm_config()
    return bool(cfg["api_key"] and cfg["base_url"] and cfg["model"])


def strip_think_tags(text: str) -> str:
    """Loại bỏ khối <think>...</think> nếu model suy luận (Qwen/DeepSeek) xuất ra."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Trích xuất object JSON đầu tiên từ phản hồi LLM (hỗ trợ markdown ```json)."""
    cleaned = strip_think_tags(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def chat_completion(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: int = 45,
) -> str:
    """Gọi OpenAI-compatible /chat/completions và trả về nội dung text."""
    cfg = get_llm_config()
    if not (cfg["api_key"] and cfg["base_url"] and cfg["model"]):
        raise RuntimeError("Thiếu cấu hình LLM_API_KEY / LLM_BASE_URL / LLM_MODEL trong .env")

    url = f"{cfg['base_url']}/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
            "User-Agent": "openai-python/1.0.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_get_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Phản hồi LLM không có choices: {data}")
    content = choices[0].get("message", {}).get("content", "")
    return strip_think_tags(content)
