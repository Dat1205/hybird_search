# Nhật ký Thay đổi (Changelog)

## [2026-11-13 18:45] - 🚀 Nâng Cấp Toàn Diện: Tối Ưu Hóa cuVS CAGRA Tiếng Việt & Benchmark Toàn Bộ Zalo Legal

### 🎯 Tối ưu hóa Vector Search Tiếng Việt (Khắc phục triệt để Recall thấp)
- **Chuyển đổi Embedding Model:**
  - Thay thế mô hình `all-MiniLM-L6-v2` (tiếng Anh) bằng `bkai-foundation-models/vietnamese-bi-encoder` (768 chiều, tối ưu riêng cho tiếng Việt).
  - Tái tạo toàn bộ 61,425 dense vectors (kích thước 180 MB float32).
- **Tối ưu hóa tham số cuVS CAGRA GPU Index:**
  - Tăng mật độ đồ thị kết nối: `graph_degree=64`, `intermediate_graph_degree=128`.
  - Tự động hóa tính toán Multi-CTA search: `search_width = max(4, (top_k + 31) // 32)` và `itopk_size = max(top_k * 2, 128)`, đảm bảo cuVS CAGRA duyệt đồ thị chuẩn xác và triệt tiêu giới hạn top-k CTA.
- **Hiệu quả cải tiến vượt bậc:**
  - **Recall@1:** Tăng từ **4.44%** lên **43.78%** (gấp ~10 lần).
  - **Recall@10:** Tăng từ **11.87%** lên **79.38%** (vượt cả BM25: 78.87%).
  - **Recall@100:** Tăng từ **24.68%** lên **92.32%**.
  - **MRR@10:** Tăng từ **0.0658** lên **0.5552** (gấp ~8.4 lần).
  - **NDCG@10:** Tăng từ **0.0768** lên **0.6125** (gấp ~8.0 lần).

---

### 📊 Suite Benchmark Chuyên Sâu (`benchmark_zalo.py`)
- Xây dựng bộ công cụ benchmark độc lập đo lường trên toàn bộ 788 queries Ground Truth của `zalo-legal`.
- Đánh giá đa chiều theo chuẩn công nghiệp:
  1. **Độ chính xác:** Recall@[1, 5, 10, 20, 50, 100], MRR@10, NDCG@10.
  2. **Phân phối độ trễ (Latency Distribution):** Đo lường Avg, Median, P90, P95, P99 với CUDA Events timing.
  3. **Thông lượng (QPS):** Đo lường cả Sequential QPS và GPU Batch Throughput ở các batch sizes [8, 16, 32, 64].
- Tự động xuất kết quả định dạng JSON (`benchmark_zalo_results.json`) và Markdown (`benchmark_zalo_report.md`).

---

### ⚡ Kết quả thực tế đạt được (788 queries Ground Truth trên Zalo Legal):
- **cuVS CAGRA GPU Kernel latency:** Đạt trung bình **2.68 ms** (Cam kết NFR < 10ms: **PASS ✅**).
- **GPU CAGRA Throughput (Sequential):** **373.1 queries/s**.
- **GPU CAGRA Batch Throughput (Batch 32):** **5,241.7 queries/s**.
- **Hybrid Search (RRF):**
  - **Recall@10:** **87.88%**
  - **Recall@20:** **93.34%**
  - **Recall@100:** **97.46%**
  - **MRR@10:** **0.6151**
  - **NDCG@10:** **0.6781**

---

## [2026-10-28 20:00] - 🌐 Tích hợp Bộ dữ liệu Tiếng Việt Chuẩn BEIR/MTEB
- Tải dữ liệu tự động với `download_data.py`: Hỗ trợ `zalo-legal` và `nq-vn`.
- Module tiền xử lý `src/1_data_prep.py` bảo toàn dấu tiếng Việt cho BM25.
- Hỗ trợ kiến trúc đa dataset trong `src/2_build_index.py` và `src/search_engine_module.py`.

---

## [2026-10-22 20:10] - 🎉 Hoàn thành Nguyên mẫu Ban đầu (AG News PoC)
- Thiết lập môi trường WSL2 + cuVS 24.10 + CuPy + CUDA 12.0.
- Xây dựng pipeline Hybrid Search cơ bản kết hợp BM25 + cuVS CAGRA qua RRF.
