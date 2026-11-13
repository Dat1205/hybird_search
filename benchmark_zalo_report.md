# 📈 Báo Cáo Benchmark Hệ Thống Tìm Kiếm Lai (Zalo Legal Dataset)

- **Tập dữ liệu:** Zalo AI Legal Text Retrieval (`zalo-legal`)
- **Quy mô Corpus:** 61,425 văn bản pháp luật
- **Số lượng câu truy vấn đánh giá:** 788 queries ground truth
- **Vector Index:** cuVS CAGRA (NVIDIA GPU ⚡) | Keyword Index: BM25Okapi
- **Thuật toán kết hợp:** Reciprocal Rank Fusion (RRF, k=60)

---

## 1. Độ Chính Xác Truy Hồi (Retrieval Accuracy)

| Phương pháp | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | Recall@100 | MRR@10 | NDCG@10 |
|---|:---: | :---: | :---: | :---: | :---: | :---:|:---:|:---:|
| **BM25 (Keyword CPU)** | 37.82% | 70.18% | 78.87% | 84.33% | 90.23% | 93.15% | 0.5196 | 0.5849 |
| **CAGRA (Semantic GPU)** | 43.78% | 71.45% | 79.38% | 84.58% | 89.40% | 92.32% | 0.5552 | 0.6125 |
| **Hybrid Search (RRF)** | 48.16% | 78.43% | 87.88% | 93.34% | 96.70% | 97.46% | 0.6151 | 0.6781 |

> 📌 **Nhận xét chất lượng:** Hybrid Search kết hợp thế mạnh khớp từ khóa chính xác của BM25 với khả năng bao quát ngữ nghĩa của CAGRA, nâng cao độ phủ văn bản pháp luật.

---

## 2. Phân Phối Độ Trễ (Latency Distribution)

| Thành phần tìm kiếm | Trung bình (Avg) | Trung vị (Median) | P90 | P95 | P99 | Min | Max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| BM25 (Keyword CPU) | 382.21 ms | 364.14 ms | 563.21 ms | 626.73 ms | 732.26 ms | 69.48 ms | 1350.73 ms |
| SentenceTransformer Encode | 12.63 ms | 10.12 ms | 23.96 ms | 25.51 ms | 27.84 ms | 6.39 ms | 32.97 ms |
| **cuVS CAGRA GPU Kernel ⚡** | 2.68 ms | 2.47 ms | 3.18 ms | 4.07 ms | 5.56 ms | 1.95 ms | 7.53 ms |
| CAGRA Total (Encode + Search) | 17.01 ms | 14.29 ms | 27.90 ms | 29.44 ms | 31.77 ms | 9.62 ms | 458.25 ms |
| RRF Fusion | 0.10 ms | 0.09 ms | 0.14 ms | 0.16 ms | 0.23 ms | 0.07 ms | 0.76 ms |
| **Hybrid Search (Toàn trình)** | 399.32 ms | 383.31 ms | 580.26 ms | 647.54 ms | 748.47 ms | 79.28 ms | 1373.55 ms |

> 🎯 **NFR Verification:** cuVS CAGRA GPU đạt trung bình **2.68 ms** (< 10ms: **PASS ✅**).

---

## 3. Thông Lượng Hệ Thống (Throughput - QPS)

### 3.1. Truy vấn đơn tuần tự (Sequential QPS)

| Thành phần | Throughput (QPS) |
|---|:---:|
| **cuVS CAGRA GPU Kernel ⚡** | **373.1 queries/s** |
| **CAGRA Total (Encode + Search)** | **58.8 queries/s** |
| **BM25 Keyword Search (CPU)** | **2.6 queries/s** |
| **Hybrid Search (Toàn trình RRF)** | **2.5 queries/s** |

### 3.2. Thông lượng xử lý theo lô (Batch Throughput QPS)

| Batch Size | Encode QPS | GPU CAGRA QPS | End-to-End Batch QPS |
|:---:|:---:|:---:|:---:|
| Batch 8 | 224.1 qps | 2795.8 qps | **207.5 qps** |
| Batch 16 | 710.1 qps | 3838.7 qps | **599.2 qps** |
| Batch 32 | 939.4 qps | 5241.7 qps | **796.6 qps** |
| Batch 64 | 741.0 qps | 4104.2 qps | **627.7 qps** |
