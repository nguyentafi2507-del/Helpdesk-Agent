# LUNA WEAR — Helpdesk Agent Tối Thiểu

## 1. Giới thiệu doanh nghiệp hư cấu

**LUNA WEAR** là cửa hàng thời trang trực tuyến chuyên cung cấp các sản phẩm quần áo phong cách tối giản, trẻ trung (áo thun oversize, áo sơ mi oxford, quần jeans, áo khoác denim, váy midi) giao hàng toàn quốc.

**Helpdesk Agent** của LUNA WEAR được thiết kế ở mức tối thiểu (MVP) nhằm tự động phân loại ý định khách hàng, tra cứu dữ liệu đơn hàng & tồn kho từ nguồn JSON, và vận hành an toàn trong vòng lặp có **ngân sách bước (Step Budget)** cùng **bộ phát hiện lặp (Loop Detector)**.

---

## 2. 5 loại yêu cầu khách hàng hay gửi

1. **Tra cứu trạng thái đơn hàng (`order_lookup`)**
   - Khách hàng cung cấp mã đơn hàng (`order_id`) hoặc số điện thoại (`phone`) để kiểm tra tiến độ giao hàng, đơn vị vận chuyển, mã vận đơn và thời gian giao dự kiến.
   - *Ví dụ:* *"Cho mình kiểm tra đơn hàng DH1002 với số điện thoại 0912345678 giao tới đâu rồi shop?"*

2. **Kiểm tra tồn kho sản phẩm (`inventory_check`)**
   - Khách hàng hỏi xem một mẫu quần áo cụ thể (theo tên/mã sản phẩm, màu sắc, kích cỡ) còn hàng hay không và giá bán hiện tại.
   - *Ví dụ:* *"Áo thun oversize cotton màu đen size L còn hàng không shop?"*

3. **Yêu cầu đổi trả / đổi size / hoàn tiền (`return_exchange`)**
   - Khách hàng muốn đổi size hoặc đổi màu sau khi nhận hàng (trong vòng 7 ngày, còn nguyên tem mác), thường cần kiểm tra lại đơn cũ và kiểm tra size muốn đổi có còn hàng hay không.
   - *Ví dụ:* *"Đơn DH1001 mình mua áo sơ mi oxford trắng size M bị chật, shop kiểm tra giúp xem size L còn hàng để đổi không?"*

4. **Tư vấn chọn size & chất liệu (`size_advice`)**
   - Khách hàng cung cấp chiều cao, cân nặng hoặc phong cách mặc để nhờ tư vấn size phù hợp (S/M/L/XL) và thông tin chất liệu vải.
   - *Ví dụ:* *"Mình cao 1m72 nặng 68kg thì mặc áo thun oversize size M hay L sẽ đẹp hơn?"*

5. **Khiếu nại giao hàng & hỗ trợ CSKH (`complaint_support`)**
   - Khách hàng phản ánh đơn giao trễ, nhận sai mẫu/thiếu sản phẩm, lỗi đường may hoặc yêu cầu kết nối trực tiếp với nhân viên CSKH.
   - *Ví dụ:* *"Đơn hàng của mình quá hẹn giao 3 ngày rồi mà chưa thấy shipper gọi, shop hỗ trợ gấp giúp mình."*

---

## 3. Cấu trúc dự án

```text
.
├── README.md           # Mô tả doanh nghiệp hư cấu & 5 loại yêu cầu khách hàng
├── requirements.txt    # Danh sách thư viện Python (Pydantic v2)
├── schemas.py          # Tính năng 1: Schema Pydantic phân loại ý định (intent, order_id, phone)
├── data/
│   ├── orders.json     # Dữ liệu giả lập đơn hàng của LUNA WEAR
│   └── inventory.json  # Dữ liệu giả lập tồn kho sản phẩm quần áo
├── tools.py            # Tính năng 2: 2 Tool tra cứu đơn hàng & tra cứu tồn kho
├── agent.py            # Vòng lặp Helpdesk Agent có StepBudget (s1_03) & LoopDetector (s1_04)
├── run_samples.py      # Script chạy 3 câu hỏi mẫu và xuất kết quả
└── runs/
    └── buoi1.txt       # Log chạy 3 câu hỏi mẫu
```

---

## 4. Hướng dẫn cài đặt & chạy

```bash
# Cài đặt thư viện
pip install -r requirements.txt

# Chạy 3 câu hỏi mẫu và ghi output vào runs/buoi1.txt
python run_samples.py
```
