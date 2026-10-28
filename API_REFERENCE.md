# 📚 Tài Liệu Tham Khảo API (API Reference)

Tài liệu tham khảo API đầy đủ cho module `search_engine_module` và script benchmark `4_benchmark`.

---

## 1. Module `search_engine_module`

### Class: `HybridSearchEngine`

Lớp quản lý cốt lõi của hệ thống tìm kiếm lai kết hợp BM25 (Keyword) và cuVS CAGRA (Vector Search) thông qua thuật toán Reciprocal Rank Fusion (RRF).

#### Constructor: `__init__`
```python
HybridSearchEngine(dataset_key: str = "zalo-legal", artifacts_dir: str = "artifacts")
```

**Tham số:**
- `dataset_key` (`str`, mặc định `"zalo-legal"`): Tên bộ dữ liệu cần tải index. Hỗ trợ `"zalo-legal"` hoặc `"nq-vn"`.
- `artifacts_dir` (`str`, mặc định `"artifacts"`): Thư mục gốc chứa các artifacts. Engine sẽ nạp dữ liệu từ đường dẫn `artifacts/{dataset_key}/`.

**Thuộc tính chính:**
- `self.corpus` (`List[Dict]`): Danh sách văn bản gốc kèm metadata (`idx`, `doc_id`, `title`, `text`, `full_text`).
- `self.id_to_idx` (`Dict[str, int]`): Bảng tra cứu từ `doc_id` sang chỉ số index trong `corpus`.
- `self.bm25_model` (`BM25Okapi`): Mô hình BM25 đã được build cho keyword search.
- `self.cagra_index`: Chỉ mục cuVS CAGRA GPU (nếu có cuVS).
- `self.sentence_model` (`SentenceTransformer`): Model tạo embedding cho câu truy vấn.
- `self.queries` (`Dict[str, str]`): Danh sách câu hỏi đánh giá ground truth `{query_id: text}`.
- `self.qrels` (`Dict[str, Dict[str, int]]`): Nhãn đánh giá ground truth `{query_id: {corpus_id: score}}`.

---

### Các phương thức tìm kiếm

#### 1. `preprocess_query`
```python
preprocess_query(query: str) -> List[str]
```
Tiền xử lý câu truy vấn tiếng Việt đồng nhất với corpus (chuyển chữ thường, trích xuất Unicode word tokens).

---

#### 2. `keyword_search`
```python
keyword_search(query: str, top_k: int = 10) -> Dict[int, int]
```
Tìm kiếm tài liệu dựa trên từ khóa bằng BM25.

**Tham số:**
- `query` (`str`): Câu truy vấn tiếng Việt.
- `top_k` (`int`, mặc định `10`): Số lượng tài liệu trả về.

**Trả về:**
- `Dict[int, int]`: Dictionary `{doc_idx: rank}` với `rank` bắt đầu từ 1.

---

#### 3. `semantic_search`
```python
semantic_search(query: str, top_k: int = 10) -> Dict[int, int]
```
Tìm kiếm tài liệu dựa trên vector ngữ nghĩa bằng **cuVS CAGRA** (tăng tốc GPU).

**Tham số:**
- `query` (`str`): Câu truy vấn tiếng Việt.
- `top_k` (`int`, mặc định `10`): Số lượng tài liệu trả về.

**Trả về:**
- `Dict[int, int]`: Dictionary `{doc_idx: rank}` với `rank` bắt đầu từ 1.

---

#### 4. `hybrid_search`
```python
hybrid_search(query: str, top_k: int = 10, rrf_k: int = 60) -> List[Dict]
```
Thực hiện tìm kiếm lai kết hợp cả hai nhánh Keyword và Semantic thông qua công thức Reciprocal Rank Fusion:
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{keyword}, \text{semantic}\}} \frac{1}{k + \text{rank}_m(d)}$$

**Tham số:**
- `query` (`str`): Câu truy vấn.
- `top_k` (`int`, mặc định `10`): Số lượng kết quả cuối cùng cần trả về.
- `rrf_k` (`int`, mặc định `60`): Tham số điều hòa $k$ trong công thức RRF.

**Cấu trúc từng phần tử trong danh sách kết quả (`Dict`):**
```python
{
    'idx': int,            # Chỉ số nội bộ trong corpus (0, 1, 2...)
    'doc_id': str,         # Mã định danh gốc trong bộ dữ liệu (VD: '100/2019/nđ-cp+6')
    'title': str,          # Tiêu đề điều luật hoặc tài liệu
    'text': str,           # Nội dung văn bản
    'full_text': str,      # Nội dung đầy đủ (tiêu đề + văn bản)
    'rrf_score': float,    # Điểm số RRF tổng hợp
    'in_keyword': bool,    # Có xuất hiện trong kết quả Keyword không
    'in_semantic': bool,   # Có xuất hiện trong kết quả Semantic không
    'kw_rank': int,        # Thứ hạng trong nhánh Keyword (None nếu không có)
    'sem_rank': int        # Thứ hạng trong nhánh Semantic (None nếu không có)
}
```

---

#### 5. `print_results`
```python
print_results(results: List[Dict], query: str)
```
Hiển thị danh sách kết quả tìm kiếm theo định dạng trực quan kèm tiêu đề, trích đoạn văn bản, điểm RRF và nguồn gốc nhánh tìm kiếm.

---

## 2. Module Đánh giá: `QrelsEvaluator` (`src/4_benchmark.py`)

Lớp chuyên biệt đo lường hiệu năng và chất lượng truy hồi dựa trên Ground Truth Qrels.

#### Constructor: `__init__`
```python
QrelsEvaluator(engine: HybridSearchEngine, k_values: List[int] = None)
```
- `engine`: Thể hiện của `HybridSearchEngine`.
- `k_values`: Danh sách các mốc $K$ cần đo Recall@K (mặc định: `[1, 5, 10, 20, 50, 100]`).

#### Phương thức chính:
- `warmup(num_warmup: int = 5)`: Khởi động GPU trước khi đo thời gian.
- `run_evaluation(num_queries: int = None) -> Dict`: Chạy đo lường toàn bộ queries được chỉ định và trả về summary dictionary gồm:
  - `accuracy`: Recall@K, MRR@10, NDCG@10 cho từng phương pháp.
  - `latency`: Phân phối thời gian (Avg, Median, P95, P99, Min, Max).
  - `throughput`: Thông lượng QPS cho từng nhánh và toàn hệ thống.
