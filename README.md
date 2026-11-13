# Hệ thống Tìm Kiếm Lai Tiếng Việt (Vietnamese Hybrid Search System)

Hệ thống tìm kiếm thông minh kết hợp **cuVS CAGRA** (GPU-accelerated vector graph search trên NVIDIA GPU) và **BM25Okapi** (keyword search trên CPU) sử dụng giải thuật kết hợp thứ hạng **Reciprocal Rank Fusion (RRF)**, được tối ưu hóa cho các bộ dữ liệu tiếng Việt theo chuẩn **BEIR / MTEB**.

---

## 📊 Bộ dữ liệu hỗ trợ (Vietnamese Benchmark Datasets)

Hệ thống hỗ trợ chuẩn dữ liệu BEIR/MTEB với đầy đủ **Corpus, Queries, và Qrels (Ground Truth)**:
1. **`zalo-legal` (`GreenNode/zalo-ai-legal-text-retrieval-vn`)**:
   - **61.425** văn bản pháp luật Việt Nam.
   - **788** câu truy vấn thực tế.
   - **793** cặp đánh giá ground truth (Qrels).
   - Embedding Model: `bkai-foundation-models/vietnamese-bi-encoder` (768 chiều).
2. **`nq-vn` (`GreenNode/nq-vn`)**:
   - **2.681.468** văn bản tri thức tổng hợp Wikipedia tiếng Việt.
   - **1.900** câu truy vấn thực tế.
   - **2.283** cặp đánh giá ground truth (Qrels).

---

## ⚡ Kết quả Benchmark Toàn diện (Tập `zalo-legal` - Toàn bộ 788 Queries Ground Truth)

Đánh giá được thực hiện tự động và trực tiếp trên 100% queries ground truth của bộ dữ liệu `zalo-legal` với mô hình embedding tiếng Việt chuyên dụng:

### 1. Độ chính xác truy hồi (Retrieval Accuracy)
| Phương pháp | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | Recall@100 | MRR@10 | NDCG@10 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BM25 (Keyword CPU)** | 37.82% | 70.18% | 78.87% | 84.33% | 90.23% | 93.15% | 0.5196 | 0.5849 |
| **cuVS CAGRA (GPU)** | 43.78% | 71.45% | 79.38% | 84.58% | 89.40% | 92.32% | 0.5552 | 0.6125 |
| **Hybrid Search (RRF)** | **48.16%** | **78.43%** | **87.88%** | **93.34%** | **96.70%** | **97.46%** | **0.6151** | **0.6781** |

> 📌 **Đặc điểm nổi bật**:
> - **cuVS CAGRA** với mô hình `vietnamese-bi-encoder` đạt độ chính xác hàng đầu ở các vị trí đầu bảng (Recall@1 vượt BM25: **43.78% vs 37.82%**, MRR@10: **0.5552 vs 0.5196**).
> - **Hybrid Search (RRF)** bổ trợ hoàn hảo giữa từ khóa chính xác và tương đồng ngữ nghĩa sâu, đẩy **Recall@10 lên 87.88%** và **Recall@100 đạt 97.46%**.

### 2. Phân phối độ trễ (Latency Distribution - đơn vị ms)
| Thành phần tìm kiếm | Trung bình (Avg) | Trung vị (Median) | P90 | P95 | P99 | Min | Max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1. BM25 (Keyword CPU) | 382.21 ms | 364.14 ms | 563.21 ms | 626.73 ms | 732.26 ms | 69.48 ms | 1350.73 ms |
| 2.1 SentenceTransformer Encode | 12.63 ms | 10.12 ms | 23.96 ms | 25.51 ms | 27.84 ms | 6.39 ms | 32.97 ms |
| **2.2 cuVS CAGRA GPU Kernel ⚡** | **2.68 ms** | **2.47 ms** | **3.18 ms** | **4.07 ms** | **5.56 ms** | **1.95 ms** | **7.53 ms** |
| 2. CAGRA Total (Encode + Search) | 17.01 ms | 14.29 ms | 27.90 ms | 29.44 ms | 31.77 ms | 9.62 ms | 458.25 ms |
| 3.1 RRF Score Fusion | 0.10 ms | 0.09 ms | 0.14 ms | 0.16 ms | 0.23 ms | 0.07 ms | 0.76 ms |
| **3. Hybrid Search (Toàn trình)** | 399.32 ms | 383.31 ms | 580.26 ms | 647.54 ms | 748.47 ms | 79.28 ms | 1373.55 ms |

> 🎯 **NFR Verification:** Tốc độ duyệt đồ thị GPU với cuVS CAGRA đạt trung bình **2.68 ms** (Cam kết NFR < 10ms: **PASS ✅**).

### 3. Thông lượng hệ thống (Throughput - QPS)

#### A. Truy vấn đơn tuần tự (Sequential QPS)
| Thành phần | Thông lượng (Throughput) |
|---|:---:|
| **cuVS CAGRA GPU Kernel ⚡** | **373.1 queries/s** |
| **CAGRA Total (Encode + Search)** | **58.8 queries/s** |
| **BM25 Keyword Search (CPU)** | **2.6 queries/s** |
| **Hybrid Search (Toàn trình RRF)** | **2.5 queries/s** |

#### B. Xử lý theo lô (Batch Throughput trên GPU)
| Batch Size | Encode QPS | GPU CAGRA QPS | End-to-End Batch QPS |
|:---:|:---:|:---:|:---:|
| Batch 8 | 224.1 qps | 2795.8 qps | **207.5 qps** |
| Batch 16 | 710.1 qps | 3838.7 qps | **599.2 qps** |
| Batch 32 | 939.4 qps | 5241.7 qps | **796.6 qps** |
| Batch 64 | 741.0 qps | 4104.2 qps | **627.7 qps** |

---

## 🛠️ Cấu trúc thư mục

```
hybrid_search_project/
├── download_data.py          # Script tải các bộ dữ liệu từ HuggingFace (BEIR/MTEB)
├── benchmark_zalo.py         # Suite benchmark toàn diện trên tập Zalo Legal
├── benchmark_zalo_report.md  # Báo cáo kết quả benchmark chi tiết (Markdown)
├── artifacts/                # Thư mục lưu trữ artifacts và chỉ mục
│   └── zalo-legal/           # Dữ liệu chỉ mục của dataset zalo-legal
│       ├── corpus.pkl        # 61.425 văn bản & tokens BM25 (357 MB)
│       ├── bm25_model.pkl    # Chỉ mục BM25 (60 MB)
│       ├── embeddings.npy    # Ma trận 61.425 × 768 float32 (180 MB)
│       ├── cagra_index.bin   # cuVS CAGRA GPU index (195 MB)
│       ├── queries.pkl       # 788 câu truy vấn thực tế
│       ├── qrels.pkl         # 793 cặp ground truth đánh giá
│       ├── model_name.txt    # bkai-foundation-models/vietnamese-bi-encoder
│       └── benchmark_zalo_results.json # Dữ liệu kết quả benchmark thô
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

### 4. Xây dựng chỉ mục GPU & CPU
```bash
# Xây dựng BM25 và cuVS CAGRA GPU với mô hình tiếng Việt chuyên dụng:
python src/2_build_index.py --dataset zalo-legal --model bkai-foundation-models/vietnamese-bi-encoder --batch_size 128
```

### 5. Tìm kiếm thử nghiệm
```bash
# Tìm kiếm 1 câu truy vấn cụ thể:
python src/3_search_engine.py --dataset zalo-legal --query "thời hạn của hợp đồng lao động xác định thời hạn"

# Chế độ tìm kiếm tương tác (Interactive mode):
python src/3_search_engine.py --dataset zalo-legal
```

### 6. Chạy Benchmark đánh giá toàn diện
```bash
# Chạy bộ benchmark chuyên biệt trên toàn bộ 788 queries Zalo Legal:
python benchmark_zalo.py --num-queries 0

# Hoặc dùng script benchmark đa năng với tham số tùy biến:
python src/4_benchmark.py --dataset zalo-legal --num_queries 100 --k_values 1,5,10,20,50,100
```

---

## 📖 Danh mục tài liệu chi tiết

- [benchmark_zalo_report.md](benchmark_zalo_report.md) - Báo cáo đầy đủ benchmark Zalo Legal
- [QUICKSTART.md](QUICKSTART.md) - Hướng dẫn chạy nhanh hệ thống từ đầu đến cuối
- [INSTALL.md](INSTALL.md) - Hướng dẫn cài đặt môi trường WSL2, CUDA và cuVS
- [API_REFERENCE.md](API_REFERENCE.md) - Tài liệu đặc tả hàm & API của `HybridSearchEngine`
- [CODE_GUIDE.md](CODE_GUIDE.md) - Phân tích chi tiết từng file mã nguồn trong dự án
- [CHANGELOG.md](CHANGELOG.md) - Nhật ký thay đổi và lịch sử nâng cấp
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Hướng dẫn giải quyết các sự cố thường gặp
