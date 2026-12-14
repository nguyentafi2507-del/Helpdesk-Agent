"""Tính năng 2: 2 Tool đọc dữ liệu giả JSON cho LUNA WEAR.

1. lookup_order: Tra cứu thông tin đơn hàng theo order_id và/hoặc phone.
2. check_inventory: Tra cứu tồn kho quần áo theo tên/mã sản phẩm, màu sắc, kích cỡ.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"


def _load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def lookup_order(
    order_id: Optional[str] = None,
    phone: Optional[str] = None,
) -> Dict[str, Any]:
    """Tool 1: Tra cứu đơn hàng từ data/orders.json theo mã đơn hàng hoặc số điện thoại."""
    if not order_id and not phone:
        return {
            "found": False,
            "orders": [],
            "message": "Cần cung cấp ít nhất mã đơn hàng (order_id) hoặc số điện thoại (phone).",
        }

    orders = _load_json(ORDERS_FILE)
    norm_id = order_id.strip().upper() if order_id else None
    norm_phone = phone.strip() if phone else None

    matched: List[Dict[str, Any]] = []
    for order in orders:
        id_match = norm_id is None or order["order_id"].upper() == norm_id
        phone_match = norm_phone is None or order["phone"] == norm_phone
        if id_match and phone_match:
            matched.append(order)

    if matched:
        return {
            "found": True,
            "orders": matched,
            "message": f"Tìm thấy {len(matched)} đơn hàng phù hợp.",
        }

    # Trường hợp cung cấp cả 2 nhưng không khớp nhau
    if norm_id and norm_phone:
        by_id = [o for o in orders if o["order_id"].upper() == norm_id]
        if by_id:
            return {
                "found": False,
                "orders": [],
                "message": (
                    f"Tìm thấy đơn hàng {norm_id} nhưng số điện thoại {norm_phone} "
                    "không khớp với thông tin đặt hàng."
                ),
            }

    return {
        "found": False,
        "orders": [],
        "message": f"Không tìm thấy đơn hàng với order_id={norm_id}, phone={norm_phone}.",
    }


def check_inventory(
    product_query: Optional[str] = None,
    size: Optional[str] = None,
    color: Optional[str] = None,
) -> Dict[str, Any]:
    """Tool 2: Tra cứu tồn kho từ data/inventory.json theo sản phẩm, kích cỡ và màu sắc."""
    if not product_query:
        return {
            "found": False,
            "matches": [],
            "message": "Vui lòng cung cấp tên hoặc mã sản phẩm cần kiểm tra tồn kho.",
        }

    products = _load_json(INVENTORY_FILE)
    query_lower = product_query.strip().lower()
    size_upper = size.strip().upper() if size else None
    color_lower = color.strip().lower() if color else None

    matches: List[Dict[str, Any]] = []
    for product in products:
        id_hit = product["product_id"].lower() == query_lower
        name_hit = query_lower in product["name"].lower() or product["name"].lower() in query_lower
        if not (id_hit or name_hit):
            continue

        filtered_variants = []
        for v in product["variants"]:
            if size_upper and v["size"].upper() != size_upper:
                continue
            if color_lower and color_lower not in v["color"].lower():
                continue
            filtered_variants.append(v)

        matches.append(
            {
                "product_id": product["product_id"],
                "name": product["name"],
                "category": product["category"],
                "price_vnd": product["price_vnd"],
                "material": product["material"],
                "variants": filtered_variants,
                "in_stock": any(v["stock"] > 0 for v in filtered_variants),
                "total_stock": sum(v["stock"] for v in filtered_variants),
            }
        )

    if not matches:
        return {
            "found": False,
            "matches": [],
            "message": f"Không tìm thấy sản phẩm nào khớp với '{product_query}'.",
        }

    return {
        "found": True,
        "matches": matches,
        "message": f"Tìm thấy {len(matches)} sản phẩm phù hợp với '{product_query}'.",
    }


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "lookup_order": lookup_order,
    "check_inventory": check_inventory,
}

TOOL_DESCRIPTIONS: Dict[str, str] = {
    "lookup_order": "Tra cứu trạng thái và chi tiết đơn hàng theo order_id hoặc phone.",
    "check_inventory": "Tra cứu số lượng tồn kho sản phẩm theo product_query, size và color.",
}
