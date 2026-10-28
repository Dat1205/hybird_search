# Hệ thống Tìm Kiếm Lai Tiếng Việt (Vietnamese Hybrid Search System)

Hệ thống tìm kiếm kết hợp **cuVS CAGRA** (GPU-accelerated vector search trên NVIDIA GPU) và **BM25** (keyword search trên CPU) sử dụng thuật toán **Reciprocal Rank Fusion (RRF)**, tối ưu cho các bộ dữ liệu tiếng Việt theo chuẩn **BEIR / MTEB**.

---

## 📊 Bộ dữ liệu hỗ trợ (Vietnamese Benchmark Datasets)

Hệ thống hỗ trợ chuẩn dữ liệu BEIR/MTEB với đầy đủ **Corpus, Queries, và Qrels (Ground Truth)**:
1. **`zalo-legal` (`GreenNode/zalo-ai-legal-text-retrieval-vn`)**:
   - **61.425** văn bản pháp luật Việt Nam.
   - **788** câu truy vấn thực tế.
   - **793** cặp đánh giá ground truth (Qrels).
2. **`nq-vn` (`GreenNode/nq-vn`)**:
   - **2.681.468** văn bản tri thức tổng hợp Wikipedia tiếng Việt.
   - **1.900** câu truy vấn.
   - **2.283** cặp đánh giá ground truth (Qrels).

---

## ⚡ Kết quả Benchmark Thực tế (Tập `zalo-legal` - RTX 5060 GPU)

Đánh giá dựa trực tiếp trên Ground Truth Qrels:

### 1. Độ chính xác truy hồi (Retrieval Accuracy)
| Phương pháp | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | Recall@100 | MRR@10 | NDCG@10 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BM25 (Keyword)** | 38.00% | 68.00% | 78.00% | 88.00% | 93.00% | **95.00%** | 0.5139 | 0.5782 |
| **CAGRA (Semantic GPU)** | 6.00% | 10.00% | 15.00% | 20.00% | 25.00% | 31.00% | 0.0811 | 0.0970 |
| **Hybrid Search (RRF)** | 29.00% | 62.00% | 73.00% | 84.00% | 92.00% | **94.00%** | 0.4224 | 0.4960 |

### 2. Độ trễ phân phối (Latency Distribution - đơn vị ms)
| Thành phần tìm kiếm | Trung bình (Avg) | Trung vị (Median) | P95 | P99 | Min | Max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. BM25 (Keyword CPU)** | 374.13 ms | 355.44 ms | 615.45 ms | 655.62 ms | 99.61 ms | 706.64 ms |
| **2. CAGRA Total (Encode + GPU)** | 11.79 ms | 9.34 ms | 19.17 ms | 21.37 ms | 7.77 ms | 97.07 ms |
| **↳ cuVS CAGRA (GPU Only ⚡)** | **2.27 ms** | **2.19 ms** | **2.72 ms** | **3.39 ms** | **1.83 ms** | **5.49 ms** |
| **3. Hybrid Search (BM25 + CAGRA)** | 386.07 ms | 364.05 ms | 624.21 ms | 673.86 ms | 112.19 ms | 716.14 ms |

> 🎯 **NFR Verification:** GPU Search với cuVS CAGRA đạt trung bình **2.27 ms** (Vượt mục tiêu < 10ms: **PASS ✅**).

### 3. Thông lượng hệ thống (Throughput - QPS)
| Thành phần | Throughput (QPS) |
|---|:---:|
| **cuVS CAGRA (GPU Kernel Only ⚡)** | **440.1 queries/giây** |
| **CAGRA Total (Encode + GPU)** | **84.8 queries/giây** |
| **BM25 (Keyword Search)** | **2.7 queries/giây** |
| **Hybrid Search (Toàn trình RRF)** | **2.6 queries/giây** |

---

## 🛠️ Cấu trúc thư mục

```
hybrid_search_project/
├── download_data.py          # Script tải các bộ dữ liệu từ HuggingFace
├── artifacts/                # Lưu trữ chỉ mục theo từng dataset
│   └── zalo-legal/           # Artifacts của zalo-legal
│       ├── corpus.pkl        # 61.425 văn bản & tokens BM25 (356 MB)
│       ├── bm25_model.pkl    # Chỉ mục BM25 (59 MB)
│       ├── embeddings.npy    # Dense vectors float32 (90 MB)
│       ├── cagra_index.bin   # cuVS CAGRA GPU index (105 MB)
│       ├── queries.pkl       # 788 câu truy vấn
│       ├── qrels.pkl         # 793 cặp ground truth
│       └── model_name.txt    # Tên model SentenceTransformer đã dùng
├── src/
│   ├── 1_data_prep.py        # Tiền xử lý văn bản, trích xuất queries & qrels
│   ├── 2_build_index.py      # Xây dựng chỉ mục BM25 + cuVS CAGRA GPU
│   ├── 3_search_engine.py    # Giao diện tìm kiếm CLI & Interactive
│   ├── 4_benchmark.py        # Đánh giá Recall@K, Latency, Throughput (QPS)
│   └── search_engine_module.py # Core class HybridSearchEngine + RRF
└── requirements.txt
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Kích hoạt môi trường
```bash
conda activate hybrid_search
```

### 2. Tải dữ liệu mới
```bash
python download_data.py
```

### 3. Tiền xử lý dữ liệu
```bash
# Tiền xử lý zalo-legal (mặc định toàn bộ 61.425 văn bản)
python src/1_data_prep.py --dataset zalo-legal

# Tiền xử lý nq-vn (hỗ trợ --limit)
python src/1_data_prep.py --dataset nq-vn --limit 10000
```

### 4. Xây dựng chỉ mục
```bash
python src/2_build_index.py --dataset zalo-legal
```

### 5. Tìm kiếm thử nghiệm
```bash
# Tìm kiếm 1 câu cụ thể:
python src/3_search_engine.py --dataset zalo-legal --query "thời hạn của hợp đồng lao động xác định thời hạn"

# Chế độ tìm kiếm tương tác (Interactive mode):
python src/3_search_engine.py --dataset zalo-legal
```

### 6. Đánh giá toàn diện với Qrels (Recall@K, Latency, QPS)
```bash
# Đánh giá 100 queries mẫu từ qrels:
python src/4_benchmark.py --dataset zalo-legal --num_queries 100

# Đánh giá toàn bộ queries trong qrels với các mốc K tùy chọn:
python src/4_benchmark.py --dataset zalo-legal --num_queries 0 --k_values 1,5,10,20,50,100
```

---

## 📖 Tài liệu chi tiết

- [QUICKSTART.md](QUICKSTART.md) - Hướng dẫn chạy nhanh trong 10 phút
- [INSTALL.md](INSTALL.md) - Hướng dẫn cài đặt môi trường WSL2 + cuVS
- [API_REFERENCE.md](API_REFERENCE.md) - Tài liệu API cho `HybridSearchEngine`
- [CODE_GUIDE.md](CODE_GUIDE.md) - Hướng dẫn chi tiết từng file mã nguồn
- [CHANGELOG.md](CHANGELOG.md) - Lịch sử cập nhật các phiên bản
