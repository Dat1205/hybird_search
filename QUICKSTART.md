# 🚀 Hướng Dẫn Khởi Động Nhanh (Quick Start Guide)

Hướng dẫn chạy toàn bộ quy trình Hybrid Search với bộ dữ liệu tiếng Việt từ đầu đến cuối trên GPU NVIDIA (sử dụng thư viện cuVS CAGRA tăng tốc phần cứng).

---

## 📋 Điều kiện tiên quyết

- ✅ Đã cài đặt WSL2 (Ubuntu Linux)
- ✅ Đã kích hoạt môi trường conda: `conda activate hybrid_search`
- ✅ Có GPU NVIDIA với CUDA support (RTX 3060, 4060, 5060...) và driver tương thích cuVS 24.10+

---

## ⚡ Các bước thực hiện tuần tự

### Bước 1: Tải dữ liệu từ HuggingFace
Chạy script tải dataset theo chuẩn BEIR/MTEB:
```bash
python download_data.py
```
Script sẽ tải:
- `GreenNode/zalo-ai-legal-text-retrieval-vn` (zalo-legal)
- `GreenNode/nq-vn` (nq-vn)

---

### Bước 2: Tiền xử lý dữ liệu (`src/1_data_prep.py`)
Chuyển đổi dữ liệu thô sang định dạng chuẩn, tách từ tiếng Việt cho BM25 và cấu trúc queries/qrels:
```bash
# Đối với zalo-legal (toàn bộ 61.425 văn bản):
python src/1_data_prep.py --dataset zalo-legal
```
**File tạo ra:**
- `artifacts/zalo-legal/corpus.pkl` (357 MB - 61.425 documents & tokens)
- `artifacts/zalo-legal/queries.pkl` (788 câu hỏi đánh giá)
- `artifacts/zalo-legal/qrels.pkl` (793 cặp ground truth)

---

### Bước 3: Xây dựng chỉ mục BM25 & cuVS CAGRA GPU (`src/2_build_index.py`)
Mã hóa vector ngữ nghĩa tiếng Việt và xây dựng đồ thị CAGRA trên GPU:
```bash
python src/2_build_index.py --dataset zalo-legal --model bkai-foundation-models/vietnamese-bi-encoder --batch_size 128
```
**File tạo ra:**
- `artifacts/zalo-legal/bm25_model.pkl` (60 MB - Chỉ mục từ khóa BM25)
- `artifacts/zalo-legal/embeddings.npy` (180 MB - 61.425 × 768 float32)
- `artifacts/zalo-legal/cagra_index.bin` (195 MB - cuVS GPU Graph Index)
- `artifacts/zalo-legal/model_name.txt` (Ghi nhận tên model embedding)

---

### Bước 4: Tìm kiếm thử nghiệm (`src/3_search_engine.py`)

#### A. Tìm kiếm truy vấn đơn từ dòng lệnh:
```bash
python src/3_search_engine.py --dataset zalo-legal --query "thời hạn hợp đồng lao động xác định thời hạn" --top_k 5
```

#### B. Chế độ tìm kiếm tương tác (Interactive Search Loop):
```bash
python src/3_search_engine.py --dataset zalo-legal
```

---

### Bước 5: Chạy Benchmark toàn diện (`benchmark_zalo.py`)
Đánh giá toàn bộ 788 queries Ground Truth để xuất đầy đủ các chỉ số:
- **Recall@[1, 5, 10, 20, 50, 100]**, **MRR@10**, **NDCG@10**
- **Latency Distribution** (Avg, Median, P90, P95, P99)
- **Sequential QPS & GPU Batch Throughput**

```bash
# Chạy benchmark trên toàn bộ 788 queries:
python benchmark_zalo.py --num-queries 0
```
Báo cáo kết quả tự động xuất tại [benchmark_zalo_report.md](benchmark_zalo_report.md).
