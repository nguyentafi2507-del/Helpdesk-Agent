"""Chạy 3 câu hỏi mẫu cho Helpdesk Agent (LUNA WEAR) và lưu output vào runs/buoi1.txt."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

from agent import HelpdeskAgent

SAMPLE_QUERIES: List[str] = [
    "Cho mình kiểm tra đơn hàng DH1002 với số điện thoại 0912345678 giao tới đâu rồi shop?",
    "Áo thun oversize cotton màu đen size L còn hàng không shop?",
    "Đơn hàng DH1001 của mình đặt áo sơ mi oxford trắng size M nhưng hơi chật, shop kiểm tra giúp đơn và xem size L còn hàng để mình đổi không?",
]

OUTPUT_PATH = Path(__file__).resolve().parent / "runs" / "buoi1.txt"


def main() -> None:
    agent = HelpdeskAgent(max_steps=5, max_repeats=2)
    lines: List[str] = [
        "=" * 78,
        "LUNA WEAR — HELPDESK AGENT TỐI THIỂU (BUỔI 1)",
        f"Thời gian chạy: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"LLM đang dùng: {agent.active_model}",
        f"Cấu hình: max_steps={agent.max_steps}, max_repeats={agent.max_repeats}",
        "=" * 78,
        "",
    ]

    for idx, query in enumerate(SAMPLE_QUERIES, start=1):
        result = agent.run(query)
        lines.append(f"--- CÂU HỎI MẪU {idx} ---")
        lines.append(f"Khách hàng: {result.user_query}")
        lines.append(
            f"Trạng thái vòng lặp: {result.stopped_reason} "
            f"(ngân sách bước đã dùng: {result.steps_used}/{result.max_steps})"
        )
        lines.append("Trace:")
        for entry in result.trace:
            lines.append(f"  {entry}")
        lines.append("Phản hồi của Helpdesk Agent:")
        for ans_line in result.final_answer.splitlines():
            lines.append(f"  {ans_line}")
        lines.append("")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines).rstrip() + "\n"
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Đã lưu kết quả 3 câu hỏi mẫu vào: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
