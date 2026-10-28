# 📖 Hướng Dẫn Code - Chi Tiết Từng File (Code Guide)

## Tổng quan cấu trúc mã nguồn

Dự án gồm các file Python chính phục vụ từng giai đoạn:

```
├── download_data.py          → Tải dữ liệu tiếng Việt từ HuggingFace (BEIR/MTEB)
src/
├── 1_data_prep.py            → Giai đoạn 2: Tiền xử lý dữ liệu, trích xuất queries & qrels
├── 2_build_index.py          → Giai đoạn 3: Xây dựng BM25 (CPU) & cuVS CAGRA (GPU)
├── 3_search_engine.py        → Giai đoạn 4: Demo CLI & Interactive Search
├── search_engine_module.py   → Class cốt lõi HybridSearchEngine & thuật toán RRF
└── 4_benchmark.py            → Giai đoạn 5: Đánh giá Ground Truth (Recall@K, Latency, QPS)
```

---

## 📄 File 1: `download_data.py`

### Mục đích:
Tải 2 bộ dữ liệu tiếng Việt theo chuẩn BEIR/MTEB từ GreenNode:
1. `GreenNode/zalo-ai-legal-text-retrieval-vn` (zalo-legal): Gồm corpus 61.425 văn bản luật, 788 queries, 793 qrels.
2. `GreenNode/nq-vn` (nq-vn): Gồm corpus 2,68 triệu văn bản tri thức, 1.900 queries, 2.283 qrels.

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
- Sử dụng cờ `re.UNICODE` để tách từ ngữ tiếng Việt có dấu chính xác.
- Bảo đảm tương thích cho thuật toán BM25.

#### 2. `prepare_dataset(dataset_key, limit, output_base)`
- Nạp corpus, queries và qrels từ HuggingFace split phù hợp (`test`).
- Trích xuất `id`, `title`, `text` và tạo `full_text = f"{title} {text}"`.
- Lưu ra các file:
  - `corpus.pkl`: Chứa văn bản và tokens cho BM25.
  - `queries.pkl`: Danh sách câu hỏi đánh giá.
  - `qrels.pkl`: Bảng nhãn ground truth cho bài kiểm thử retrieval.

---

## 📄 File 3: `src/2_build_index.py`

### Mục đích:
Xây dựng chỉ mục kép: BM25 (CPU) và cuVS CAGRA (NVIDIA GPU).

### Các bước chính:
1. **Xây dựng BM25 Index:**
   ```python
   from rank_bm25 import BM25Okapi
   bm25_model = BM25Okapi(tokenized_corpus)
   ```
2. **Tạo Dense Embeddings trên GPU:**
   - Sử dụng `SentenceTransformer` (mặc định: `all-MiniLM-L6-v2` hoặc model tiếng Việt tùy chọn).
   - Tối ưu hóa encode theo batch size (mặc định: 128) với `normalize_embeddings=True`.
   - Lưu trữ `embeddings.npy` (float32).
3. **Xây dựng cuVS CAGRA Index (GPU):**
   ```python
   embeddings_gpu = cp.asarray(embeddings)
   index_params = cagra.IndexParams(
       metric="inner_product",
       build_algo="nn_descent"
   )
   cagra_idx = cagra.build(index_params, embeddings_gpu)
   cagra.save(str(dataset_dir / "cagra_index.bin"), cagra_idx)
   ```

---

## 📄 File 4: `src/search_engine_module.py`

### Mục đích:
Class `HybridSearchEngine` quản lý nạp chỉ mục và tìm kiếm lai.

### Xử lý kỹ thuật quan trọng trên cuVS CAGRA:
Khi tìm kiếm với `top_k` lớn, cuVS yêu cầu `num_cta_per_query * 32 >= top_k`:
```python
search_width = max(1, (top_k + 31) // 32)
search_params = cagra.SearchParams(
    itopk_size=max(top_k, 64),
    search_width=search_width
)
distances, neighbors = cagra.search(
    search_params,
    self.cagra_index,
    query_embedding_gpu,
    top_k
)
```

### Thuật toán Reciprocal Rank Fusion (RRF):
$$RRF(d) = \sum_{m \in \{kw, sem\}} \frac{1}{60 + \text{rank}_m(d)}$$
Tài liệu xuất hiện đồng thời trong cả nhánh Keyword và Semantic với thứ hạng cao sẽ được đẩy lên đầu danh sách.

---

## 📄 File 5: `src/4_benchmark.py`

### Mục đích:
Đánh giá độ chính xác truy hồi theo ground truth `qrels` kết hợp đo lường hiệu năng.

### Các metrics đo lường:
1. **Recall@K:**
   $$\text{Recall@K} = \frac{|\text{retrieved[:K]} \cap \text{relevant}|}{|\text{relevant}|}$$
   Đo tại các mốc $K \in \{1, 5, 10, 20, 50, 100\}$.
2. **MRR@10 (Mean Reciprocal Rank):** Đánh giá vị trí xuất hiện của tài liệu liên quan đầu tiên.
3. **NDCG@10:** Đánh giá chất lượng xếp hạng giảm dần có trọng số.
4. **Latency Distribution:**
   - Dùng CUDA Events (`cp.cuda.Event`) để đo thời gian kernel GPU độc lập.
   - Thống kê: Avg, Median, P95, P99, Min, Max.
5. **Throughput (QPS):**
   - Đo lường số câu truy vấn hoàn thành trên 1 giây.
