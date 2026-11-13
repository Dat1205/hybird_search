"""
Giai đoạn 4: Xây dựng Core Search Engine & RRF
Mục tiêu: Class quản lý tìm kiếm lai với thuật toán Reciprocal Rank Fusion (RRF)

Hỗ trợ dữ liệu tiếng Việt theo chuẩn BEIR/MTEB:
  - zalo-legal: GreenNode/zalo-ai-legal-text-retrieval-vn
  - nq-vn:      GreenNode/nq-vn

Sử dụng:
  python src/3_search_engine.py --dataset zalo-legal
  python src/3_search_engine.py --dataset nq-vn
"""

import pickle
import re
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional

try:
    import cupy as cp
    from cuvs.neighbors import cagra
    CUVS_AVAILABLE = True
except ImportError:
    CUVS_AVAILABLE = False

FAISS_AVAILABLE = False
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    pass


class HybridSearchEngine:
    """
    Hệ thống tìm kiếm lai kết hợp BM25 và Vector Search với RRF.

    Hỗ trợ dữ liệu tiếng Việt theo chuẩn BEIR/MTEB với các trường:
      - corpus: (idx, doc_id, title, text, full_text)
      - queries: {query_id: query_text}
      - qrels: {query_id: {corpus_id: score}}
    """

    def __init__(self, dataset_key: str = "zalo-legal", artifacts_dir: str = "artifacts"):
        """
        Khởi tạo search engine và load các index.

        Args:
            dataset_key: Tên bộ dữ liệu ('zalo-legal' hoặc 'nq-vn')
            artifacts_dir: Thư mục gốc chứa artifacts
        """
        # Chuẩn hóa tên dataset
        self.dataset_key = "zalo-legal" if "zalo" in dataset_key.lower() else "nq-vn"
        self.artifacts_dir = Path(artifacts_dir) / self.dataset_key
        print(f"Đang khởi tạo Hybrid Search Engine [{self.dataset_key}]...")

        if not self.artifacts_dir.exists():
            raise FileNotFoundError(
                f"Không tìm thấy thư mục {self.artifacts_dir}/. "
                f"Vui lòng chạy: python src/1_data_prep.py --dataset {self.dataset_key} && "
                f"python src/2_build_index.py --dataset {self.dataset_key}"
            )

        # 1. Load corpus
        print("  - Đang load corpus...")
        with open(self.artifacts_dir / "corpus.pkl", "rb") as f:
            data = pickle.load(f)
        self.corpus = data['corpus']
        self.id_to_idx = data.get('id_to_idx', {})
        print(f"    ✓ Đã load {len(self.corpus):,} documents")

        # 2. Load BM25 model
        print("  - Đang load BM25 index...")
        with open(self.artifacts_dir / "bm25_model.pkl", "rb") as f:
            self.bm25_model = pickle.load(f)
        print("    ✓ Đã load BM25 index")

        # 3. Load embeddings
        self.embeddings = None
        emb_path = self.artifacts_dir / "embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path)
            print(f"    ✓ Đã load embeddings ({self.embeddings.shape})")

        # 4. Detect vector search backend & load index
        self.vector_backend = None
        self.cagra_index = None
        self.faiss_index = None
        self.sentence_model = None

        if CUVS_AVAILABLE:
            cagra_path = self.artifacts_dir / "cagra_index.bin"
            if cagra_path.exists():
                print("  - Đang load CAGRA index (cuVS GPU)...")
                self.cagra_index = cagra.load(str(cagra_path))
                self.vector_backend = "cuvs"
                print("    ✓ Đã load CAGRA index vào GPU")

        if self.vector_backend is None and FAISS_AVAILABLE:
            faiss_path = self.artifacts_dir / "faiss_index.bin"
            if faiss_path.exists():
                print("  - Đang load FAISS index...")
                self.faiss_index = faiss.read_index(str(faiss_path))
                self.vector_backend = "faiss"
                print(f"    ✓ Đã load FAISS index ({self.faiss_index.ntotal:,} vectors)")

        if self.vector_backend is None and self.embeddings is not None:
            self.vector_backend = "numpy"
            print("    ⚠️  Không có CAGRA/FAISS - dùng numpy brute-force cho vector search")

        # 5. Load SentenceTransformer model
        if self.vector_backend is not None:
            # Kiểm tra xem có cấu hình tên model không
            model_name = "bkai-foundation-models/vietnamese-bi-encoder"
            model_name_file = self.artifacts_dir / "model_name.txt"
            if model_name_file.exists():
                model_name = model_name_file.read_text(encoding="utf-8").strip()

            print(f"  - Đang load Sentence Transformer [{model_name}]...")
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
            self.sentence_model = SentenceTransformer(model_name, device=device)
            print(f"    ✓ Đã load {model_name} (device={device})")
        else:
            print("    ⚠️  Không có vector index/embeddings - chỉ hỗ trợ keyword search")

        # 6. Load queries & qrels nếu có (cho evaluation)
        self.queries = None
        self.qrels = None

        queries_path = self.artifacts_dir / "queries.pkl"
        if queries_path.exists():
            with open(queries_path, "rb") as f:
                self.queries = pickle.load(f)
            print(f"    ✓ Đã load {len(self.queries):,} queries")

        qrels_path = self.artifacts_dir / "qrels.pkl"
        if qrels_path.exists():
            with open(qrels_path, "rb") as f:
                self.qrels = pickle.load(f)
            print(f"    ✓ Đã load qrels ({len(self.qrels):,} queries có ground truth)")

        print("✓ Khởi tạo hoàn tất!\n")

    def preprocess_query(self, query: str) -> List[str]:
        """Tiền xử lý query tiếng Việt đồng nhất với corpus (Unicode word tokens)"""
        if not query:
            return []
        query = query.lower()
        tokens = re.findall(r'\w+', query, re.UNICODE)
        return tokens

    def keyword_search(self, query: str, top_k: int = 10) -> Dict[int, int]:
        """
        Tìm kiếm bằng BM25 (keyword search).

        Returns:
            Dict[doc_idx, rank] - Rank bắt đầu từ 1
        """
        tokens = self.preprocess_query(query)
        if not tokens:
            return {}

        scores = self.bm25_model.get_scores(tokens)
        if not isinstance(scores, np.ndarray):
            scores = np.asarray(scores)

        # Lọc các docs có điểm > 0
        positive_indices = np.where(scores > 0)[0]
        if len(positive_indices) == 0:
            return {}

        # Sắp xếp lấy top_k
        if len(positive_indices) > top_k:
            top_part = np.argpartition(scores[positive_indices], -top_k)[-top_k:]
            sorted_top_part = top_part[np.argsort(-scores[positive_indices][top_part])]
            top_indices = positive_indices[sorted_top_part]
        else:
            top_indices = positive_indices[np.argsort(-scores[positive_indices])]

        return {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(top_indices)}

    def semantic_search(self, query: str, top_k: int = 10) -> Dict[int, int]:
        """
        Tìm kiếm bằng Vector Search (CAGRA GPU / FAISS / NumPy).

        Returns:
            Dict[doc_idx, rank] - Rank bắt đầu từ 1
        """
        if self.vector_backend is None or self.sentence_model is None:
            return {}

        query_embedding = self.sentence_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        if self.vector_backend == "cuvs":
            query_embedding_gpu = cp.asarray(
                query_embedding.reshape(1, -1), dtype=cp.float32
            )
            search_width = max(4, (top_k + 31) // 32)
            search_params = cagra.SearchParams(
                itopk_size=max(top_k * 2, 128),
                search_width=search_width
            )
            distances, neighbors = cagra.search(
                search_params,
                self.cagra_index,
                query_embedding_gpu,
                top_k
            )
            neighbors = cp.asnumpy(neighbors)[0]
            return {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(neighbors) if doc_idx >= 0}

        elif self.vector_backend == "faiss":
            query_vec = query_embedding.reshape(1, -1).astype(np.float32)
            distances, neighbors = self.faiss_index.search(query_vec, top_k)
            neighbors = neighbors[0]
            return {int(doc_idx): rank + 1
                    for rank, doc_idx in enumerate(neighbors)
                    if doc_idx >= 0}

        elif self.vector_backend == "numpy":
            query_vec = query_embedding.reshape(1, -1).astype(np.float32)
            scores = np.dot(self.embeddings, query_vec.T).flatten()
            if len(scores) > top_k:
                top_part = np.argpartition(scores, -top_k)[-top_k:]
                top_indices = top_part[np.argsort(-scores[top_part])]
            else:
                top_indices = np.argsort(scores)[::-1][:top_k]
            return {int(idx): rank + 1 for rank, idx in enumerate(top_indices)}

        return {}

    def hybrid_search(self, query: str, top_k: int = 10, rrf_k: int = 60) -> List[Dict]:
        """
        Tìm kiếm lai sử dụng Reciprocal Rank Fusion (RRF).

        Args:
            query: Câu truy vấn tiếng Việt
            top_k: Số kết quả trả về
            rrf_k: Hệ số điều hòa k trong RRF (mặc định 60)

        Returns:
            List các dict chứa thông tin văn bản và điểm RRF
        """
        # Thu thập ứng viên gấp đôi top_k từ cả 2 nhánh để tăng độ phủ
        search_k = max(top_k * 2, 20)

        keyword_results = self.keyword_search(query, search_k)
        semantic_results = self.semantic_search(query, search_k)

        # Tính RRF score
        rrf_scores = {}
        all_doc_ids = set(keyword_results.keys()) | set(semantic_results.keys())

        for doc_idx in all_doc_ids:
            score = 0.0
            if doc_idx in keyword_results:
                score += 1.0 / (rrf_k + keyword_results[doc_idx])
            if doc_idx in semantic_results:
                score += 1.0 / (rrf_k + semantic_results[doc_idx])
            rrf_scores[doc_idx] = score

        # Sắp xếp theo RRF score giảm dần
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        # Ánh xạ trả về chi tiết văn bản
        results = []
        for doc_idx, rrf_score in sorted_docs:
            doc = self.corpus[doc_idx]
            results.append({
                'idx': doc_idx,
                'doc_id': doc['doc_id'],
                'title': doc.get('title', ''),
                'text': doc['text'],
                'full_text': doc.get('full_text', doc['text']),
                'rrf_score': rrf_score,
                'in_keyword': doc_idx in keyword_results,
                'in_semantic': doc_idx in semantic_results,
                'kw_rank': keyword_results.get(doc_idx),
                'sem_rank': semantic_results.get(doc_idx)
            })

        return results

    def print_results(self, results: List[Dict], query: str):
        """In kết quả tìm kiếm đẹp mắt"""
        print(f"\n🔍 Kết quả tìm kiếm cho: '{query}'")
        print("=" * 85)

        if not results:
            print("  (Không tìm thấy kết quả phù hợp)")
            print("=" * 85)
            return

        for i, result in enumerate(results, 1):
            title = result.get('title', '')
            title_str = f" | Tiêu đề: {title}" if title else ""
            kw_str = f"#{result['kw_rank']}" if result['in_keyword'] else "-"
            sem_str = f"#{result['sem_rank']}" if result['in_semantic'] else "-"

            print(f"\n[{i}] RRF Score: {result['rrf_score']:.5f} (ID: {result['doc_id']}){title_str}")
            print(f"    Nguồn: Keyword [{kw_str}] | Semantic [{sem_str}]")

            text = result['text'].strip().replace("\n", " ")
            if len(text) > 220:
                text = text[:220] + "..."
            print(f"    Trích đoạn: {text}")

        print("\n" + "=" * 85)
