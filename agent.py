"""Vòng lặp Helpdesk Agent có ngân sách bước (s1_03) và bộ phát hiện lặp (s1_04).

Thành phần chính:
- StepBudget (s1_03): Giới hạn số bước tối đa để agent không chạy vô hạn.
- LoopDetector (s1_04): Phát hiện lời gọi tool lặp lại liên tiếp, lặp quá ngưỡng
  hoặc lặp theo chu kỳ A -> B -> A -> B để dừng sớm an toàn.
- HelpdeskAgent: Kết hợp IntentClassification (Pydantic) + 2 Tool JSON + vòng lặp ReAct.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from llm_client import (
    chat_completion,
    extract_json_object,
    get_llm_config,
    is_llm_configured,
)
from schemas import IntentClassification, IntentType, classify_intent
from tools import TOOL_DESCRIPTIONS, TOOL_REGISTRY


class StepBudget:
    """Ngân sách bước cho vòng lặp Agent (dựa trên s1_03)."""

    def __init__(self, max_steps: int = 5) -> None:
        if max_steps < 1:
            raise ValueError("max_steps phải >= 1")
        self.max_steps = max_steps
        self.steps_used = 0

    def can_continue(self) -> bool:
        return self.steps_used < self.max_steps

    def consume(self) -> int:
        if not self.can_continue():
            raise RuntimeError(f"Đã hết ngân sách bước ({self.steps_used}/{self.max_steps})")
        self.steps_used += 1
        return self.steps_used

    def remaining(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    def summary(self) -> str:
        return f"{self.steps_used}/{self.max_steps}"


class LoopDetector:
    """Bộ phát hiện vòng lặp lời gọi tool (dựa trên s1_04)."""

    def __init__(self, max_repeats: int = 2) -> None:
        if max_repeats < 1:
            raise ValueError("max_repeats phải >= 1")
        self.max_repeats = max_repeats
        self.history: List[str] = []

    @staticmethod
    def _make_signature(tool_name: str, args: Dict[str, Any]) -> str:
        canonical_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
        return f"{tool_name}({canonical_args})"

    def check_and_record(
        self,
        tool_name: str,
        args: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """Kiểm tra lời gọi tool có bị lặp không; nếu an toàn thì ghi nhận vào lịch sử."""
        sig = self._make_signature(tool_name, args)

        # 1. Phát hiện lặp liên tiếp (A -> A)
        if self.history and self.history[-1] == sig:
            return True, f"Phát hiện lặp liên tiếp cùng lời gọi tool: {sig}"

        # 2. Phát hiện tổng số lần lặp vượt ngưỡng
        if self.history.count(sig) >= self.max_repeats:
            return True, f"Lời gọi tool {sig} đã lặp lại {self.max_repeats} lần"

        # 3. Phát hiện lặp theo chu kỳ 2 bước (A -> B -> A -> B)
        if (
            len(self.history) >= 3
            and self.history[-2] == sig
            and self.history[-3] == self.history[-1]
        ):
            return True, f"Phát hiện vòng lặp chu kỳ (A -> B -> A -> B) tại: {sig}"

        self.history.append(sig)
        return False, None


@dataclass
class AgentResult:
    """Kết quả đầy đủ của một phiên chạy Helpdesk Agent."""

    user_query: str
    classification: IntentClassification
    final_answer: str
    steps_used: int
    max_steps: int
    stopped_reason: str  # "completed" | "loop_detected" | "budget_exhausted"
    llm_model: str = "rule-based"
    trace: List[str] = field(default_factory=list)


PlannerFn = Callable[
    [IntentClassification, List[Dict[str, Any]]],
    Dict[str, Any],
]

AGENT_SYSTEM_PROMPT = """Bạn là Helpdesk Agent của cửa hàng quần áo LUNA WEAR.
Nhiệm vụ của bạn là hỗ trợ khách hàng theo vòng lặp ReAct (Thought -> Action -> Observation -> Final Answer).

Các tool bạn có thể gọi:
1. lookup_order(order_id: str | null, phone: str | null)
   - Tra cứu đơn hàng theo mã đơn (VD: "DH1001") hoặc số điện thoại (VD: "0912345678").
2. check_inventory(product_query: str, size: str | null, color: str | null)
   - Tra cứu tồn kho sản phẩm quần áo theo tên/mã sản phẩm, size và màu sắc.

Quy tắc quan trọng:
- KHÔNG tự bịa dữ liệu đơn hàng hay tồn kho; phải gọi tool tương ứng trước khi trả lời.
- KHÔNG gọi lại cùng một tool với cùng tham số đã gọi trước đó.
- Với yêu cầu đổi size (return_exchange), hãy gọi lookup_order trước (nếu có mã đơn/SĐT) VÀ gọi check_inventory để kiểm tra size muốn đổi còn hàng không, rồi mới trả lời cuối.
- Trả về DUY NHẤT một JSON object hợp lệ (không giải thích ngoài JSON) theo 1 trong 2 dạng:
  Dạng 1 (gọi tool):
  {"type": "tool", "thought": "lý do ngắn gọn", "tool_name": "lookup_order" | "check_inventory", "args": {...}}
  Dạng 2 (trả lời cuối cho khách bằng tiếng Việt thân thiện, đầy đủ thông tin từ tool):
  {"type": "final", "thought": "lý do ngắn gọn", "answer": "câu trả lời chi tiết cho khách hàng"}"""


class HelpdeskAgent:
    """Helpdesk Agent tối thiểu cho cửa hàng thời trang LUNA WEAR."""

    def __init__(
        self,
        max_steps: int = 5,
        max_repeats: int = 2,
        planner: Optional[PlannerFn] = None,
        use_llm: bool = True,
    ) -> None:
        self.max_steps = max_steps
        self.max_repeats = max_repeats
        self.use_llm = use_llm
        self._custom_planner = planner
        self._current_query = ""
        self.active_model = (
            get_llm_config()["model"] if (use_llm and is_llm_configured() and planner is None) else "rule-based"
        )
        self.planner = planner or (
            self._llm_planner if (use_llm and is_llm_configured()) else self._default_planner
        )

    def _llm_planner(
        self,
        clf: IntentClassification,
        observations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Dùng LLM (ví dụ Qwen-27B) để quyết định gọi tool hay trả lời cuối."""
        obs_text = (
            json.dumps(observations, ensure_ascii=False)
            if observations
            else "Chưa có tool nào được gọi."
        )
        user_prompt = (
            f"Tin nhắn khách hàng: {self._current_query}\n"
            f"Kết quả phân loại ý định (Pydantic): {clf.to_json()}\n"
            f"Kết quả các bước gọi tool trước đó (Observations): {obs_text}\n\n"
            "Hãy quyết định bước tiếp theo và trả về DUY NHẤT JSON hợp lệ."
        )
        try:
            raw = chat_completion(
                messages=[
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=700,
            )
            action = extract_json_object(raw)
            if action.get("type") == "tool" and action.get("tool_name") in TOOL_REGISTRY:
                args = action.get("args") or {}
                if isinstance(args, dict):
                    return {
                        "type": "tool",
                        "thought": str(action.get("thought", "")),
                        "tool_name": action["tool_name"],
                        "args": args,
                    }
            if action.get("type") == "final" and action.get("answer"):
                return {
                    "type": "final",
                    "thought": str(action.get("thought", "")),
                    "answer": str(action["answer"]),
                }
        except Exception:
            pass

        # Fallback an toàn nếu LLM trả sai format hoặc lỗi kết nối
        return self._default_planner(clf, observations)

    def _default_planner(
        self,
        clf: IntentClassification,
        observations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Bộ lập kế hoạch quyết định bước tiếp theo: gọi tool hoặc trả lời cuối."""
        called_tools = [obs["tool_name"] for obs in observations]

        if clf.intent == IntentType.ORDER_LOOKUP:
            if "lookup_order" not in called_tools and (clf.order_id or clf.phone):
                return {
                    "type": "tool",
                    "thought": "Khách muốn tra cứu đơn hàng; gọi tool lookup_order để lấy trạng thái mới nhất.",
                    "tool_name": "lookup_order",
                    "args": {"order_id": clf.order_id, "phone": clf.phone},
                }
            return {
                "type": "final",
                "thought": "Đã có thông tin đơn hàng (hoặc cần hỏi thêm mã đơn/SĐT), tổng hợp câu trả lời cho khách.",
                "answer": self._format_order_answer(clf, observations),
            }

        if clf.intent == IntentType.INVENTORY_CHECK:
            if "check_inventory" not in called_tools and clf.product_query:
                return {
                    "type": "tool",
                    "thought": "Khách hỏi tình trạng tồn kho; gọi tool check_inventory để kiểm tra kho JSON.",
                    "tool_name": "check_inventory",
                    "args": {
                        "product_query": clf.product_query,
                        "size": clf.size,
                        "color": clf.color,
                    },
                }
            return {
                "type": "final",
                "thought": "Đã có dữ liệu tồn kho, tổng hợp phản hồi cho khách.",
                "answer": self._format_inventory_answer(clf, observations),
            }

        if clf.intent == IntentType.RETURN_EXCHANGE:
            if "lookup_order" not in called_tools and (clf.order_id or clf.phone):
                return {
                    "type": "tool",
                    "thought": "Khách yêu cầu đổi size/đổi trả; bước 1 tra cứu đơn hàng để xác nhận điều kiện đổi trả.",
                    "tool_name": "lookup_order",
                    "args": {"order_id": clf.order_id, "phone": clf.phone},
                }

            if "check_inventory" not in called_tools:
                product_query = clf.product_query
                color = clf.color
                # Nếu khách không nhắc lại tên sản phẩm/màu, lấy từ đơn hàng vừa tra cứu
                order_obs = self._get_observation(observations, "lookup_order")
                if order_obs and order_obs["result"].get("found"):
                    first_item = order_obs["result"]["orders"][0]["items"][0]
                    product_query = product_query or first_item["name"]
                    color = color or first_item["color"]

                if product_query:
                    return {
                        "type": "tool",
                        "thought": "Bước 2 kiểm tra tồn kho size khách muốn đổi bằng tool check_inventory.",
                        "tool_name": "check_inventory",
                        "args": {
                            "product_query": product_query,
                            "size": clf.size,
                            "color": color,
                        },
                    }

            return {
                "type": "final",
                "thought": "Đã kiểm tra xong thông tin đơn hàng và tồn kho size cần đổi; tổng hợp hướng dẫn đổi trả.",
                "answer": self._format_return_exchange_answer(clf, observations),
            }

        if clf.intent == IntentType.SIZE_ADVICE:
            return {
                "type": "final",
                "thought": "Khách cần tư vấn chọn size, trả lời trực tiếp dựa trên bảng size LUNA WEAR.",
                "answer": (
                    "Chào bạn, LUNA WEAR gửi bạn bảng tư vấn size tham khảo:\n"
                    "- Size S: 45–54kg (cao 1m50–1m62)\n"
                    "- Size M: 55–64kg (cao 1m60–1m70)\n"
                    "- Size L: 65–74kg (cao 1m68–1m78)\n"
                    "- Size XL: 75–85kg (cao 1m75–1m85)\n"
                    "Nếu bạn thích mặc rộng thoải mái (form oversize), bạn có thể giữ đúng size theo bảng trên."
                ),
            }

        if clf.intent == IntentType.COMPLAINT_SUPPORT:
            if "lookup_order" not in called_tools and (clf.order_id or clf.phone):
                return {
                    "type": "tool",
                    "thought": "Khách gửi khiếu nại có kèm thông tin đơn; tra cứu đơn trước khi chuyển CSKH.",
                    "tool_name": "lookup_order",
                    "args": {"order_id": clf.order_id, "phone": clf.phone},
                }
            return {
                "type": "final",
                "thought": "Ghi nhận khiếu nại và chuyển tiếp CSKH ưu tiên xử lý.",
                "answer": (
                    "LUNA WEAR rất xin lỗi vì trải nghiệm chưa tốt của bạn. "
                    "Hệ thống đã ghi nhận yêu cầu khiếu nại và chuyển trực tiếp tới bộ phận CSKH ưu tiên "
                    "(Hotline: 1900-6868). Nhân viên sẽ liên hệ lại với bạn trong vòng 30 phút."
                ),
            }

        return {
            "type": "final",
            "thought": "Ý định chưa rõ ràng, hỏi thêm thông tin cần thiết từ khách hàng.",
            "answer": (
                "Chào bạn, mình là trợ lý ảo của LUNA WEAR. Mình có thể hỗ trợ tra cứu đơn hàng, "
                "kiểm tra tồn kho, tư vấn size hoặc hỗ trợ đổi trả. Bạn vui lòng cung cấp thêm "
                "mã đơn hàng (VD: DH1001), số điện thoại hoặc tên sản phẩm bạn quan tâm nhé!"
            ),
        }

    @staticmethod
    def _get_observation(
        observations: List[Dict[str, Any]],
        tool_name: str,
    ) -> Optional[Dict[str, Any]]:
        for obs in reversed(observations):
            if obs["tool_name"] == tool_name:
                return obs
        return None

    def _format_order_answer(
        self,
        clf: IntentClassification,
        observations: List[Dict[str, Any]],
    ) -> str:
        obs = self._get_observation(observations, "lookup_order")
        if obs is None:
            return (
                "Để kiểm tra đơn hàng, bạn vui lòng cung cấp mã đơn hàng (ví dụ: DH1001) "
                "hoặc số điện thoại đặt hàng giúp LUNA WEAR nhé."
            )
        result = obs["result"]
        if not result.get("found"):
            return f"Rất tiếc, {result.get('message')} Bạn vui lòng kiểm tra lại giúp shop nhé."

        order = result["orders"][0]
        items_text = ", ".join(
            f"{it['name']} (Màu {it['color']}, Size {it['size']} x{it['quantity']})"
            for it in order["items"]
        )
        return (
            f"Chào {order['customer_name']}, thông tin đơn hàng {order['order_id']} của bạn như sau:\n"
            f"- Trạng thái: {order['status']}\n"
            f"- Sản phẩm: {items_text}\n"
            f"- Tổng tiền: {order['total_vnd']:,}đ\n"
            f"- Đơn vị vận chuyển: {order['shipping_carrier'] or 'Chưa bàn giao'}\n"
            f"- Mã vận đơn: {order['tracking_code'] or 'Chưa có'}\n"
            f"- Dự kiến giao hàng: {order['estimated_delivery'] or 'Không áp dụng'}"
        )

    def _format_inventory_answer(
        self,
        clf: IntentClassification,
        observations: List[Dict[str, Any]],
    ) -> str:
        obs = self._get_observation(observations, "check_inventory")
        if obs is None:
            return "Bạn đang muốn kiểm tra tồn kho mẫu quần áo nào (tên sản phẩm, màu, size) ạ?"
        result = obs["result"]
        if not result.get("found"):
            return f"Rất tiếc, {result.get('message')} Bạn có thể nhắn tên sản phẩm khác để shop kiểm tra nhé."

        product = result["matches"][0]
        variants = product["variants"]
        if not variants:
            return (
                f"Sản phẩm {product['name']} ({product['price_vnd']:,}đ) hiện không có phiên bản "
                f"màu '{clf.color or 'bất kỳ'}' size '{clf.size or 'bất kỳ'}'."
            )

        lines = [
            f"Thông tin tồn kho sản phẩm **{product['name']}** ({product['product_id']} — {product['price_vnd']:,}đ, {product['material']}):"
        ]
        for v in variants:
            status = f"Còn {v['stock']} sản phẩm" if v["stock"] > 0 else "Hết hàng"
            lines.append(f"- Màu {v['color']}, Size {v['size']}: {status}")
        return "\n".join(lines)

    def _format_return_exchange_answer(
        self,
        clf: IntentClassification,
        observations: List[Dict[str, Any]],
    ) -> str:
        order_obs = self._get_observation(observations, "lookup_order")
        inv_obs = self._get_observation(observations, "check_inventory")

        parts: List[str] = []
        if order_obs and order_obs["result"].get("found"):
            order = order_obs["result"]["orders"][0]
            eligible_txt = (
                "Đủ điều kiện đổi size trong vòng 7 ngày kể từ ngày nhận hàng"
                if order.get("return_eligible")
                else "Hiện chưa đủ điều kiện đổi trả tự động (cần CSKH hỗ trợ thêm)"
            )
            parts.append(
                f"1. Thông tin đơn hàng {order['order_id']} ({order['customer_name']}): "
                f"Trạng thái '{order['status']}' (giao ngày {order.get('delivered_at') or 'N/A'}) — {eligible_txt}."
            )
        elif clf.order_id or clf.phone:
            parts.append(f"1. Không tìm thấy đơn hàng khớp với mã {clf.order_id or clf.phone}.")

        if inv_obs and inv_obs["result"].get("found"):
            product = inv_obs["result"]["matches"][0]
            variants = product["variants"]
            if variants and any(v["stock"] > 0 for v in variants):
                v = variants[0]
                parts.append(
                    f"2. Kiểm tra kho đổi size: {product['name']} (Màu {v['color']}, Size {v['size']}) "
                    f"hiện CÒN {v['stock']} sản phẩm."
                )
                parts.append(
                    "3. Hướng dẫn đổi hàng: Bạn giữ nguyên tem mác sản phẩm, nhắn xác nhận địa chỉ nhận "
                    "để LUNA WEAR tạo đơn đổi 2 chiều miễn phí ship lần đầu nhé!"
                )
            else:
                parts.append(
                    f"2. Kiểm tra kho đổi size: Rất tiếc {product['name']} size {clf.size or ''} hiện đang HẾT HÀNG. "
                    "Bạn có thể chọn đổi sang màu/mẫu khác cùng giá trị hoặc hoàn tiền trong 7 ngày."
                )

        if not parts:
            return (
                "Để hỗ trợ đổi size/đổi trả, bạn vui lòng cung cấp mã đơn hàng (VD: DH1001) "
                "và size/màu bạn muốn đổi giúp LUNA WEAR nhé."
            )
        return "\n".join(parts)

    def run(self, user_query: str) -> AgentResult:
        """Chạy vòng lặp Helpdesk Agent với StepBudget và LoopDetector."""
        self._current_query = user_query
        trace: List[str] = []
        classification = classify_intent(
            user_query,
            use_llm=(self.use_llm and self._custom_planner is None),
        )
        trace.append(f"[LLM MODEL] {self.active_model}")
        trace.append(f"[INTENT SCHEMA] {classification.to_json()}")

        budget = StepBudget(max_steps=self.max_steps)
        detector = LoopDetector(max_repeats=self.max_repeats)
        observations: List[Dict[str, Any]] = []

        while budget.can_continue():
            step_num = budget.consume()
            action = self.planner(classification, observations)
            thought = action.get("thought", "")
            trace.append(f"[STEP {step_num}/{self.max_steps}] Thought: {thought}")

            if action.get("type") == "final":
                answer = action.get("answer", "")
                trace.append(f"[STEP {step_num}/{self.max_steps}] Final Answer ready.")
                return AgentResult(
                    user_query=user_query,
                    classification=classification,
                    final_answer=answer,
                    steps_used=budget.steps_used,
                    max_steps=budget.max_steps,
                    stopped_reason="completed",
                    llm_model=self.active_model,
                    trace=trace,
                )

            if action.get("type") == "tool":
                tool_name = action["tool_name"]
                args = action.get("args", {})
                trace.append(
                    f"[STEP {step_num}/{self.max_steps}] Action: {tool_name}({json.dumps(args, ensure_ascii=False)})"
                )

                is_loop, loop_reason = detector.check_and_record(tool_name, args)
                if is_loop:
                    trace.append(f"[LOOP DETECTOR] STOP — {loop_reason}")
                    fallback = (
                        "Hệ thống phát hiện vòng lặp truy vấn bất thường và đã dừng tự động để bảo vệ phiên hỗ trợ. "
                        "Yêu cầu của bạn đã được chuyển tới nhân viên CSKH LUNA WEAR (Hotline: 1900-6868)."
                    )
                    return AgentResult(
                        user_query=user_query,
                        classification=classification,
                        final_answer=fallback,
                        steps_used=budget.steps_used,
                        max_steps=budget.max_steps,
                        stopped_reason="loop_detected",
                        llm_model=self.active_model,
                        trace=trace,
                    )

                tool_fn = TOOL_REGISTRY.get(tool_name)
                if tool_fn is None:
                    result: Dict[str, Any] = {"error": f"Tool không tồn tại: {tool_name}"}
                else:
                    result = tool_fn(**args)

                observations.append({"tool_name": tool_name, "args": args, "result": result})
                trace.append(
                    f"[STEP {step_num}/{self.max_steps}] Observation: {json.dumps(result, ensure_ascii=False)}"
                )

        trace.append(f"[STEP BUDGET] STOP — Đã hết ngân sách bước ({budget.summary()}).")
        exhausted_msg = (
            f"Đã hết ngân sách bước xử lý ({budget.summary()}). "
            "LUNA WEAR sẽ chuyển yêu cầu của bạn cho nhân viên CSKH hỗ trợ trực tiếp."
        )
        return AgentResult(
            user_query=user_query,
            classification=classification,
            final_answer=exhausted_msg,
            steps_used=budget.steps_used,
            max_steps=budget.max_steps,
            stopped_reason="budget_exhausted",
            llm_model=self.active_model,
            trace=trace,
        )
