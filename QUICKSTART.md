# 🚀 Hướng Dẫn Khởi Động Nhanh (Quick Start Guide)

Hướng dẫn chạy toàn bộ quy trình Hybrid Search với bộ dữ liệu tiếng Việt từ đầu đến cuối.

---

## 📋 Điều kiện tiên quyết

- ✅ Đã cài đặt WSL2 (Ubuntu)
- ✅ Đã kích hoạt môi trường conda: `conda activate hybrid_search`
- ✅ Có GPU NVIDIA với CUDA support (ví dụ RTX 5060, 4060, 3060...)

---

## ⚡ Các bước thực hiện

### Bước 1: Tải dữ liệu mới
Chạy script tải dataset từ HuggingFace:
```bash
python download_data.py
```
Script sẽ tải:
- `GreenNode/zalo-ai-legal-text-retrieval-vn` (zalo-legal)
- `GreenNode/nq-vn` (nq-vn)

---

### Bước 2: Tiền xử lý dữ liệu (`src/1_data_prep.py`)
Chuyển đổi dữ liệu thô sang định dạng chuẩn và tokenize cho BM25:
```bash
# Đối với zalo-legal (61.425 văn bản):
python src/1_data_prep.py --dataset zalo-legal
```
**File tạo ra:**
- `artifacts/zalo-legal/corpus.pkl` (356 MB - 61.425 documents + tokens)
- `artifacts/zalo-legal/queries.pkl` (788 câu hỏi đánh giá)
- `artifacts/zalo-legal/qrels.pkl` (793 cặp ground truth)

---

### Bước 3: Xây dựng chỉ mục BM25 & cuVS CAGRA GPU (`src/2_build_index.py`)
Mã hóa dense vectors và xây dựng đồ thị CAGRA trên GPU:
```bash
python src/2_build_index.py --dataset zalo-legal --batch_size 128
```
**File tạo ra:**
- `artifacts/zalo-legal/bm25_model.pkl` (60 MB)
- `artifacts/zalo-legal/embeddings.npy` (90 MB - 61.425 × 384 float32)
- `artifacts/zalo-legal/cagra_index.bin` (105 MB - cuVS GPU Index)
- `artifacts/zalo-legal/model_name.txt` (Ghi nhớ tên model embedding)

---

### Bước 4: Chạy thử nghiệm tìm kiếm (`src/3_search_engine.py`)

#### 4.1. Tìm kiếm một câu truy vấn cụ thể:
```bash
python src/3_search_engine.py --dataset zalo-legal --query "thời hạn của hợp đồng lao động xác định thời hạn"
```

#### 4.2. Chế độ tìm kiếm tương tác (Interactive):
```bash
python src/3_search_engine.py --dataset zalo-legal
```
Gõ bất kỳ câu hỏi nào bằng tiếng Việt để xem kết quả xếp hạng RRF kết hợp giữa Keyword và Semantic.

---

### Bước 5: Đánh giá Benchmark toàn diện dựa trên Qrels (`src/4_benchmark.py`)

Đo lường trực tiếp **Recall@K**, **Latency**, và **Throughput (QPS)** theo ground truth:

```bash
# Đo lường trên 100 câu truy vấn:
python src/4_benchmark.py --dataset zalo-legal --num_queries 100 --k_values 1,5,10,20,50,100

# Hoặc chạy toàn bộ 788 câu truy vấn trong tập qrels:
python src/4_benchmark.py --dataset zalo-legal --num_queries 0
```

**Bảng kết quả mẫu hiển thị:**
1. **Độ chính xác:** Recall@1, Recall@5, Recall@10, Recall@20, Recall@50, Recall@100, MRR@10, NDCG@10
2. **Độ trễ:** Avg, Median, P95, P99, Min, Max (đo riêng kernel GPU cuVS CAGRA)
3. **Thông lượng:** QPS cho từng nhánh tìm kiếm và toàn hệ thống RRF.
