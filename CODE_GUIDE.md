# 📖 Hướng Dẫn Code - Chi Tiết Từng File (Code Guide)

## Tổng quan cấu trúc mã nguồn

Dự án gồm các file Python phục vụ pipeline tìm kiếm lai hoàn chỉnh:

```
├── download_data.py          → Tải dữ liệu tiếng Việt từ HuggingFace (BEIR/MTEB)
├── benchmark_zalo.py         → Suite benchmark chuyên sâu toàn bộ 788 queries Zalo Legal
├── benchmark_zalo_report.md  → Báo cáo kết quả benchmark cập nhật
src/
├── 1_data_prep.py            → Giai đoạn tiền xử lý dữ liệu, trích xuất corpus, queries & qrels
├── 2_build_index.py          → Giai đoạn xây dựng BM25 (CPU) & cuVS CAGRA (GPU)
├── 3_search_engine.py        → Giao diện tìm kiếm tương tác & CLI
├── search_engine_module.py   → Lớp cốt lõi HybridSearchEngine & thuật toán Reciprocal Rank Fusion (RRF)
└── 4_benchmark.py            → Đánh giá Ground Truth tổng quát (Recall@K, Latency, QPS)
```

---

## 📄 File 1: `download_data.py`

### Mục đích:
Tải 2 bộ dữ liệu tiếng Việt theo chuẩn BEIR/MTEB từ GreenNode:
1. `GreenNode/zalo-ai-legal-text-retrieval-vn` (`zalo-legal`): Gồm corpus 61.425 văn bản luật, 788 queries, 793 qrels.
2. `GreenNode/nq-vn` (`nq-vn`): Gồm corpus 2,68 triệu văn bản tri thức, 1.900 queries, 2.283 qrels.

---

## 📄 File 2: `src/1_data_prep.py`

### Mục đích:
Tiền xử lý văn bản tiếng Việt, lưu trữ theo thư mục `artifacts/{dataset_key}/`.

### Các hàm cốt lõi:

#### 1. `preprocess_text(text: str) -> List[str]`
```python
def preprocess_text(text: str):
    if not text:
        return []
    text = text.lower()
    tokens = re.findall(r'\w+', text, re.UNICODE)
    return tokens
```
- Sử dụng regex với cờ `re.UNICODE` để tách từ ngữ tiếng Việt có dấu chuẩn xác.
- Bảo đảm tương thích và tối ưu độ phủ cho thuật toán BM25Okapi.

#### 2. `prepare_dataset(dataset_key, limit, output_base)`
- Nạp corpus, queries và qrels từ HuggingFace split phù hợp (`test`).
- Trích xuất `id`, `title`, `text` và tạo `full_text = f"{title} {text}"`.
- Lưu ra các file:
  - `corpus.pkl`: Chứa danh sách văn bản và danh sách tokens tương ứng.
  - `queries.pkl`: Từ điển `{query_id: query_text}`.
  - `qrels.pkl`: Từ điển ground truth `{query_id: [corpus_id, ...]}`.

---

## 📄 File 3: `src/2_build_index.py`

### Mục đích:
Xây dựng chỉ mục từ khóa BM25 trên CPU và chỉ mục đồ thị cuVS CAGRA trên GPU NVIDIA.

### Điểm kỹ thuật quan trọng:
1. **SentenceTransformer Model Tiếng Việt**:
   - Sử dụng model: `bkai-foundation-models/vietnamese-bi-encoder` (768 chiều).
   - Mã hóa hàng loạt theo batch size (`batch_size=128`), chuẩn hóa L2 (`normalize_embeddings=True`).
2. **Cấu hình cuVS CAGRA GPU**:
   - Khởi tạo `cagra.IndexParams`:
     ```python
     index_params = cagra.IndexParams(
         metric="sqeuclidean",
         graph_degree=64,
         intermediate_graph_degree=128,
         build_algo="nn_descent"
     )
     ```
   - Xây dựng chỉ mục trực tiếp trên VRAM GPU và lưu file nhị phân `cagra_index.bin`.

---

## 📄 File 4: `src/search_engine_module.py` & `src/3_search_engine.py`

### Mục đích:
Triển khai bộ máy tìm kiếm lai `HybridSearchEngine` kết hợp BM25 + cuVS CAGRA.

### Kỹ thuật cốt lõi:

#### 1. Giải thuật Reciprocal Rank Fusion (RRF):
$$RRF\_Score(d) = \sum_{m \in \{BM25, CAGRA\}} \frac{1}{k + rank_m(d)}$$
với hằng số tiêu chuẩn $k = 60$.

#### 2. Tự động điều chỉnh Multi-CTA Search Parameter:
cuVS CAGRA yêu cầu phần cứng `num_cta_per_query * 32 >= top_k`. Module tự động thiết lập:
```python
search_width = max(4, (top_k + 31) // 32)
itopk_size = max(top_k * 2, 128)
search_params = cagra.SearchParams(
    max_queries=1,
    itopk_size=itopk_size,
    search_width=search_width
)
```
Giúp tránh hoàn toàn lỗi giới hạn phần cứng và mở rộng tối đa không gian duyệt đồ thị.

---

## 📄 File 5: `benchmark_zalo.py`

### Mục đích:
Thực hiện benchmark đánh giá hiệu năng và chất lượng toàn diện trên 100% (788 câu truy vấn) Ground Truth của tập Zalo Legal.

### Các bảng chỉ số xuất ra:
1. **Độ chính xác:** Recall@[1, 5, 10, 20, 50, 100], MRR@10, NDCG@10.
2. **Phân phối độ trễ (Latency Distribution):** Đo đạc bằng `torch.cuda.Event` cho GPU kernel và `time.perf_counter` độ phân giải cao cho CPU.
3. **Thông lượng (QPS):** Đo lường cả đơn tuần tự (Sequential) và xử lý theo lô đa luồng trên GPU (Batch throughput ở batch 8, 16, 32, 64).
