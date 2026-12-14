"""Tính năng 1: Schema Pydantic cho phân loại ý định (Intent Classification).

Định nghĩa schema Pydantic với các trường chính:
- intent: Loại ý định khách hàng (5 nhóm yêu cầu của LUNA WEAR)
- order_id: Mã đơn hàng (nếu có, ví dụ: DH1001)
- phone: Số điện thoại khách hàng (nếu có, ví dụ: 0912345678)
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, validator

from llm_client import chat_completion, extract_json_object, is_llm_configured


class IntentType(str, Enum):
    """5 loại yêu cầu khách hàng hay gửi tới LUNA WEAR + unknown."""

    ORDER_LOOKUP = "order_lookup"
    INVENTORY_CHECK = "inventory_check"
    RETURN_EXCHANGE = "return_exchange"
    SIZE_ADVICE = "size_advice"
    COMPLAINT_SUPPORT = "complaint_support"
    UNKNOWN = "unknown"


class IntentClassification(BaseModel):
    """Schema Pydantic cho kết quả phân loại ý định khách hàng."""

    intent: IntentType = Field(
        ...,
        description="Loại ý định của khách hàng thuộc 1 trong 5 nhóm yêu cầu.",
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Mã đơn hàng nếu khách có đề cập (ví dụ: DH1001).",
    )
    phone: Optional[str] = Field(
        default=None,
        description="Số điện thoại khách hàng đã chuẩn hóa (ví dụ: 0912345678).",
    )
    product_query: Optional[str] = Field(
        default=None,
        description="Tên hoặc mã sản phẩm quần áo khách hàng đề cập.",
    )
    size: Optional[str] = Field(
        default=None,
        description="Kích cỡ sản phẩm khách hàng hỏi (S, M, L, XL, 28..34).",
    )
    color: Optional[str] = Field(
        default=None,
        description="Màu sắc sản phẩm khách hàng hỏi.",
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Độ tin cậy của kết quả phân loại ý định (0.0 - 1.0).",
    )

    @validator("order_id", pre=True)
    def normalize_order_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().upper().replace("#", "")
        if not cleaned:
            return None
        if not re.fullmatch(r"DH\d{3,6}", cleaned):
            raise ValueError(f"Mã đơn hàng không hợp lệ: '{value}' (định dạng đúng: DH1001)")
        return cleaned

    @validator("phone", pre=True)
    def normalize_phone(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        digits = re.sub(r"[\s.\-()]", "", str(value).strip())
        if digits.startswith("+84"):
            digits = "0" + digits[3:]
        if not digits:
            return None
        if not re.fullmatch(r"0\d{8,10}", digits):
            raise ValueError(f"Số điện thoại không hợp lệ: '{value}'")
        return digits

    @validator("size", pre=True)
    def normalize_size(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        return cleaned or None

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dict (tương thích cả Pydantic v1 và v2)."""
        if hasattr(self, "model_dump"):
            return self.model_dump(mode="json")
        raw = self.dict()
        raw["intent"] = self.intent.value
        return raw

    def to_json(self) -> str:
        """Xuất JSON có dấu tiếng Việt đẹp mắt."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


# Danh sách màu sắc và từ khóa sản phẩm của cửa hàng thời trang LUNA WEAR
KNOWN_COLORS = [
    "đen",
    "trắng",
    "xanh navy",
    "xanh dương",
    "xanh rêu",
    "be",
    "kem",
    "xám",
    "nâu",
    "hồng",
    "đỏ",
]

KNOWN_PRODUCTS = [
    "áo thun oversize cotton",
    "áo thun oversize",
    "áo sơ mi oxford",
    "áo sơ mi",
    "quần jeans ống suông",
    "quần jeans",
    "áo khoác denim",
    "áo khoác",
    "váy midi linen",
    "váy midi",
    "áo polo pique",
    "áo polo",
]


def _extract_order_id(text: str) -> Optional[str]:
    match = re.search(r"\b#?(DH\d{3,6})\b", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _extract_phone(text: str) -> Optional[str]:
    match = re.search(r"(?<!\d)((?:\+84|0)(?:[\s.\-]?\d){8,10})(?!\d)", text)
    if not match:
        return None
    digits = re.sub(r"[\s.\-]", "", match.group(1))
    if digits.startswith("+84"):
        digits = "0" + digits[3:]
    return digits if re.fullmatch(r"0\d{8,10}", digits) else None


def _extract_product(text_lower: str) -> Optional[str]:
    # Ưu tiên mã sản phẩm SPxxx nếu có
    code_match = re.search(r"\b(SP\d{3})\b", text_lower, flags=re.IGNORECASE)
    if code_match:
        return code_match.group(1).upper()
    for name in KNOWN_PRODUCTS:
        if name in text_lower:
            return name
    return None


def _extract_color(text_lower: str) -> Optional[str]:
    for color in KNOWN_COLORS:
        if re.search(rf"\b{re.escape(color)}\b", text_lower):
            return color
    return None


def _extract_size(text: str) -> Optional[str]:
    # Nếu khách nhắc nhiều size (ví dụ: "đổi từ size M sang size L" hoặc "size M hơi chật, xem size L"),
    # ưu tiên size cuối cùng (size mục tiêu muốn kiểm tra/đổi).
    matches = re.findall(
        r"\b(?:size|cỡ)\s*(XXL|XL|XS|S|M|L|2[89]|3[0-4])\b",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    return None


INTENT_SYSTEM_PROMPT = """Bạn là bộ phân loại ý định (Intent Classifier) cho cửa hàng quần áo LUNA WEAR.
Phân tích tin nhắn khách hàng và trả về DUY NHẤT một JSON object hợp lệ (không giải thích thêm) theo schema:
{
  "intent": "order_lookup" | "inventory_check" | "return_exchange" | "size_advice" | "complaint_support" | "unknown",
  "order_id": string hoặc null (định dạng DH + số, ví dụ "DH1001"),
  "phone": string hoặc null (số điện thoại VN 9-11 chữ số, ví dụ "0912345678"),
  "product_query": string hoặc null (tên hoặc mã sản phẩm quần áo),
  "size": string hoặc null (size mục tiêu khách muốn kiểm tra/đổi, ví dụ "L", "M", "31"),
  "color": string hoặc null (màu sắc sản phẩm),
  "confidence": number từ 0.0 đến 1.0
}
Lưu ý:
- Nếu khách hỏi đổi size (ví dụ: mua size M nhưng chật, muốn đổi sang size L) thì intent là "return_exchange" và size là size mục tiêu ("L").
- Chỉ trả về JSON thuần, không bọc markdown."""


def _classify_intent_rule_based(message: str) -> IntentClassification:
    """Phân loại ý định bằng rule-based (fallback khi không dùng LLM)."""
    text_lower = message.lower()

    order_id = _extract_order_id(message)
    phone = _extract_phone(message)
    product_query = _extract_product(text_lower)
    color = _extract_color(text_lower)
    size = _extract_size(message)

    # Phân loại theo ưu tiên ngữ cảnh
    if any(
        kw in text_lower
        for kw in (
            "đổi size",
            "đổi trả",
            "hoàn tiền",
            "trả hàng",
            "đổi sang",
            "đổi giúp",
            "để đổi",
            "đổi không",
            "muốn đổi",
            "bị chật",
            "hơi chật",
            "bị rộng",
            "hơi rộng",
        )
    ):
        intent = IntentType.RETURN_EXCHANGE
        confidence = 0.94
    elif any(kw in text_lower for kw in ("khiếu nại", "quá hẹn", "giao trễ", "giao chậm", "thiếu hàng", "sai mẫu", "hàng lỗi", "rách", "bẩn")):
        intent = IntentType.COMPLAINT_SUPPORT
        confidence = 0.92
    elif any(kw in text_lower for kw in ("tư vấn size", "chọn size", "mặc size nào", "size nào vừa", "cao 1m", "nặng", "chất liệu")):
        intent = IntentType.SIZE_ADVICE
        confidence = 0.90
    elif any(kw in text_lower for kw in ("đơn hàng", "đơn của mình", "giao tới đâu", "vận chuyển", "mã vận đơn", "kiểm tra đơn", "tra đơn")) or (order_id is not None and "còn hàng" not in text_lower):
        intent = IntentType.ORDER_LOOKUP
        confidence = 0.95
    elif any(kw in text_lower for kw in ("còn hàng", "tồn kho", "hết hàng", "còn size", "còn màu", "còn không", "giá bao nhiêu")) or product_query is not None:
        intent = IntentType.INVENTORY_CHECK
        confidence = 0.93
    else:
        intent = IntentType.UNKNOWN
        confidence = 0.50

    return IntentClassification(
        intent=intent,
        order_id=order_id,
        phone=phone,
        product_query=product_query,
        size=size,
        color=color,
        confidence=confidence,
    )


def classify_intent(message: str, use_llm: bool = True) -> IntentClassification:
    """Phân loại ý định khách hàng (dùng LLM nếu đã cấu hình .env, fallback rule-based)."""
    if use_llm and is_llm_configured():
        try:
            raw = chat_completion(
                messages=[
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": message},
                ],
                temperature=0.0,
                max_tokens=300,
            )
            data = extract_json_object(raw)
            return IntentClassification(**data)
        except Exception:
            # Fallback an toàn nếu LLM trả sai định dạng hoặc lỗi mạng
            return _classify_intent_rule_based(message)

    return _classify_intent_rule_based(message)
