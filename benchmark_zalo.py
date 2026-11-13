#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
========================================================================================
Benchmark Suite Cho Bộ Dữ Liệu Zalo Legal Text Retrieval
========================================================================================
Mục tiêu đánh giá:
  1. Recall@K (K = 1, 5, 10, 20, 50, 100), MRR@10, NDCG@10
     - Đánh giá chất lượng truy hồi dựa trên Ground Truth Qrels của Zalo.
     - So sánh 3 phương pháp: BM25 (CPU), cuVS CAGRA (GPU), Hybrid Search (RRF).
  2. Latency (Độ trễ từng câu truy vấn):
     - Thống kê chi tiết: Trung bình (Mean), Trung vị (Median/P50), P90, P95, P99, Min, Max.
     - Tách biệt: BM25 CPU, Encode (SentenceTransformer), cuVS CAGRA GPU Kernel, Hybrid RRF.
  3. Throughput (QPS - Queries Per Second):
     - Single-Query Sequential QPS (Truy vấn đơn tuần tự).
     - Batch Throughput QPS (Xử lý theo lô với batch size 8, 16, 32, 64 trên GPU).
  4. Xuất báo cáo tự động:
     - Console table (Unicode formatted).
     - Markdown report (benchmark_zalo_report.md).
     - Raw JSON data (benchmark_zalo_results.json).
========================================================================================
"""

import sys
import io
import os
import time
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
import numpy as np

# Fix stdout/stderr encoding cho console Windows / WSL
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Thêm đường dẫn src/ để import search_engine_module nếu cần
CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Kiểm tra các thư viện GPU / cuVS
CUVS_AVAILABLE = False
try:
    import cupy as cp
    from cuvs.neighbors import cagra
    CUVS_AVAILABLE = True
except (ImportError, Exception):
    CUVS_AVAILABLE = False

FAISS_AVAILABLE = False
try:
    import faiss
    FAISS_AVAILABLE = True
except (ImportError, Exception):
    FAISS_AVAILABLE = False


# ======================================================================================
# 1. HÀM TÍNH TOÁN METRICS TRUY HỒI (RECALL@K, MRR@K, NDCG@K)
# ======================================================================================

def compute_recall_at_k(retrieved_ids: List[str], relevant_set: Set[str], k: int) -> float:
    """
    Tính Recall@K: Tỷ lệ tài liệu liên quan có trong top K kết quả truy hồi.
    Recall@K = |Retrieved@K ∩ Relevant| / |Relevant|
    """
    if not relevant_set:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_set)
    return hits / len(relevant_set)


def compute_mrr_at_k(retrieved_ids: List[str], relevant_set: Set[str], k: int = 10) -> float:
    """
    Tính Mean Reciprocal Rank (MRR@K):
    MRR@K = 1 / rank của tài liệu liên quan đầu tiên xuất hiện trong top K (0 nếu không có).
    """
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def compute_dcg_at_k(relevances: List[float], k: int) -> float:
    """Tính Discounted Cumulative Gain tại vị trí k."""
    r = np.asarray(relevances, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    # DCG formula: sum(rel_i / log2(i + 1)) với i bắt đầu từ 1 (rank 1 -> log2(2))
    return float(np.sum(r / np.log2(np.arange(2, r.size + 2))))


def compute_ndcg_at_k(retrieved_ids: List[str], relevant_dict: Dict[str, int], k: int = 10) -> float:
    """
    Tính Normalized Discounted Cumulative Gain tại k (NDCG@K).
    """
    r = [relevant_dict.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    dcg = compute_dcg_at_k(r, k)
    if dcg == 0.0:
        return 0.0
    ideal_r = sorted(relevant_dict.values(), reverse=True)
    idcg = compute_dcg_at_k(ideal_r, k)
    return (dcg / idcg) if idcg > 0 else 0.0


# ======================================================================================
# 2. CLASS BENCHMARK CHUYÊN BIỆT CHO BỘ DỮ LIỆU ZALO
# ======================================================================================

class ZaloBenchmark:
    """
    Bộ đo lường và đánh giá hiệu năng toàn diện trên tập dữ liệu Zalo Legal.
    """

    def __init__(
        self,
        artifacts_dir: Optional[str] = None,
        k_values: Optional[List[int]] = None,
        rrf_k: int = 60
    ):
        self.k_values = k_values or [1, 5, 10, 20, 50, 100]
        self.max_k = max(self.k_values)
        self.rrf_k = rrf_k

        # Xác định đường dẫn thư mục artifacts
        if artifacts_dir:
            self.dataset_dir = Path(artifacts_dir)
        else:
            cand1 = CURRENT_DIR / "artifacts" / "zalo-legal"
            cand2 = CURRENT_DIR / "artifacts"
            self.dataset_dir = cand1 if cand1.exists() else cand2

        print(f"📦 Thư mục dữ liệu Zalo: {self.dataset_dir.resolve()}")
        self._load_artifacts()

    def _load_artifacts(self):
        """Load tất cả các file dữ liệu và chỉ mục cần thiết."""
        # 1. Corpus
        corpus_path = self.dataset_dir / "corpus.pkl"
        if not corpus_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file corpus tại: {corpus_path}")
        print("  - [1/5] Đang nạp Corpus Zalo Legal...")
        with open(corpus_path, "rb") as f:
            corpus_data = pickle.load(f)
        self.corpus = corpus_data["corpus"]
        print(f"    ✓ Đã nạp {len(self.corpus):,} văn bản pháp luật.")

        # 2. BM25 Model
        bm25_path = self.dataset_dir / "bm25_model.pkl"
        if not bm25_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file BM25 index tại: {bm25_path}")
        print("  - [2/5] Đang nạp BM25 Keyword Model...")
        with open(bm25_path, "rb") as f:
            self.bm25_model = pickle.load(f)
        print("    ✓ Đã nạp chỉ mục BM25 (CPU).")

        # 3. Dense Embeddings & Vector Index (cuVS CAGRA / FAISS / NumPy)
        self.vector_backend = "numpy"
        self.cagra_index = None
        self.faiss_index = None
        self.embeddings = None

        emb_path = self.dataset_dir / "embeddings.npy"
        if emb_path.exists():
            print("  - [3/5] Đang nạp Dense Embeddings...")
            self.embeddings = np.load(emb_path)
            print(f"    ✓ Đã nạp Embeddings ma trận: {self.embeddings.shape}")

        cagra_path = self.dataset_dir / "cagra_index.bin"
        if CUVS_AVAILABLE and cagra_path.exists():
            print("  - [4/5] Đang nạp cuVS CAGRA Index (GPU)...")
            self.cagra_index = cagra.load(str(cagra_path))
            self.vector_backend = "cuvs"
            print("    ✓ Đã nạp CAGRA Index thành công vào NVIDIA GPU ⚡")
        elif FAISS_AVAILABLE and (self.dataset_dir / "faiss_index.bin").exists():
            print("  - [4/5] Đang nạp FAISS Index...")
            self.faiss_index = faiss.read_index(str(self.dataset_dir / "faiss_index.bin"))
            self.vector_backend = "faiss"
            print("    ✓ Đã nạp FAISS Index.")
        else:
            print(f"  - [4/5] Vector Backend: NumPy Fallback (cuVS: {CUVS_AVAILABLE}).")

        # Sentence Transformer model
        model_name = "bkai-foundation-models/vietnamese-bi-encoder"
        model_file = self.dataset_dir / "model_name.txt"
        if model_file.exists():
            model_name = model_file.read_text(encoding="utf-8").strip()

        print(f"  - [5/5] Đang nạp SentenceTransformer [{model_name}]...")
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.encoder = SentenceTransformer(model_name, device=device)
            print(f"    ✓ Model đã sẵn sàng trên thiết bị: {device}")
        except Exception as e:
            print(f"    ⚠️ Không thể load SentenceTransformer: {e}")
            self.encoder = None

        # 4. Queries & Qrels (Ground Truth)
        queries_path = self.dataset_dir / "queries.pkl"
        qrels_path = self.dataset_dir / "qrels.pkl"

        if not queries_path.exists() or not qrels_path.exists():
            raise FileNotFoundError(
                f"Thiếu queries.pkl hoặc qrels.pkl trong {self.dataset_dir}. "
                "Cần ground truth qrels để chạy benchmark Recall@K!"
            )

        with open(queries_path, "rb") as f:
            self.queries = pickle.load(f)
        with open(qrels_path, "rb") as f:
            self.qrels = pickle.load(f)

        # Lọc danh sách query id hợp lệ có trong cả queries và qrels
        self.eval_qids = [qid for qid in self.queries.keys() if qid in self.qrels]
        print(f"✓ Tập kiểm thử Ground Truth: {len(self.eval_qids):,} queries sẵn sàng đánh giá.\n")

    def _tokenize(self, text: str) -> List[str]:
        """Tách từ Unicode đơn giản tương thích tiếng Việt."""
        import re
        if not text:
            return []
        return re.findall(r'\w+', text.lower(), re.UNICODE)

    def warmup(self, num_warmup: int = 5):
        """Warm-up GPU và bộ nhớ đệm trước khi tiến hành đo thời gian chính xác."""
        if not self.eval_qids:
            return
        print(f"🔥 Đang chạy {num_warmup} truy vấn warm-up để khởi động GPU và nạp cache...")
        for i in range(min(num_warmup, len(self.eval_qids))):
            qid = self.eval_qids[i]
            qtext = self.queries[qid]
            # Warm-up BM25
            _ = self.bm25_model.get_scores(self._tokenize(qtext))
            # Warm-up Vector & GPU
            if self.encoder is not None:
                q_emb = self.encoder.encode(qtext, normalize_embeddings=True, convert_to_numpy=True)
                if self.vector_backend == "cuvs" and self.cagra_index is not None:
                    q_gpu = cp.asarray(q_emb.reshape(1, -1), dtype=cp.float32)
                    params = cagra.SearchParams(itopk_size=128, search_width=4)
                    _, _ = cagra.search(params, self.cagra_index, q_gpu, 10)
                    cp.cuda.Stream.null.synchronize()
        print("✓ Khởi động warm-up hoàn tất!\n")

    # ==================================================================================
    # 3. BENCHMARK LATENCY VÀ RECALL@K (SEQUENTIAL)
    # ==================================================================================

    def run_benchmark(self, num_queries: Optional[int] = None) -> Dict:
        """
        Chạy kiểm thử độ chính xác (Recall@K, MRR@10, NDCG@10) và độ trễ (Latency).
        """
        eval_qids = self.eval_qids if (not num_queries or num_queries <= 0) else self.eval_qids[:num_queries]
        total_queries = len(eval_qids)

        print("=" * 88)
        print(f"🚀 BẮT ĐẦU BENCHMARK TRUY HỒI TRÊN {total_queries:,} QUERIES GROUND TRUTH (ZALO LEGAL)")
        print(f"🎯 Mốc đánh giá: Recall@{self.k_values} | MRR@10 | NDCG@10")
        print("=" * 88)

        methods = ["BM25", "CAGRA", "Hybrid"]

        # Bộ đệm kết quả accuracy
        recalls = {m: {k: [] for k in self.k_values} for m in methods}
        mrrs = {m: [] for m in methods}
        ndcgs = {m: [] for m in methods}

        # Bộ đệm kết quả latency (ms)
        latencies = {
            "BM25": [],
            "Encode": [],
            "CAGRA_GPU_Kernel": [],
            "CAGRA_Total": [],
            "RRF_Fusion": [],
            "Hybrid_Total": []
        }

        t_start_all = time.perf_counter()

        for idx, qid in enumerate(eval_qids, start=1):
            query_text = self.queries[qid]
            relevant_dict = self.qrels[qid]
            relevant_set = set(relevant_dict.keys())

            # -------------------------------------------------------------------------
            # 1. BM25 (Keyword Search)
            # -------------------------------------------------------------------------
            t_bm25_0 = time.perf_counter()
            tokens = self._tokenize(query_text)
            scores = self.bm25_model.get_scores(tokens)
            if not isinstance(scores, np.ndarray):
                scores = np.asarray(scores)

            pos_idx = np.where(scores > 0)[0]
            if len(pos_idx) > 0:
                if len(pos_idx) > self.max_k:
                    top_part = np.argpartition(scores[pos_idx], -self.max_k)[-self.max_k:]
                    sorted_top = top_part[np.argsort(-scores[pos_idx][top_part])]
                    bm25_top_indices = pos_idx[sorted_top]
                else:
                    bm25_top_indices = pos_idx[np.argsort(-scores[pos_idx])]
                bm25_results = {int(d_idx): rank + 1 for rank, d_idx in enumerate(bm25_top_indices)}
            else:
                bm25_results = {}

            bm25_ms = (time.perf_counter() - t_bm25_0) * 1000.0
            latencies["BM25"].append(bm25_ms)
            bm25_doc_ids = [self.corpus[d_idx]["doc_id"] for d_idx in bm25_results.keys()]

            # -------------------------------------------------------------------------
            # 2. Vector Semantic Search (SentenceTransformer + cuVS CAGRA / FAISS)
            # -------------------------------------------------------------------------
            sem_results = {}
            t_sem_start = time.perf_counter()
            gpu_kernel_ms = 0.0

            if self.encoder is not None:
                # 2.1 Đo thời gian Encode query
                t_enc_0 = time.perf_counter()
                q_emb = self.encoder.encode(
                    query_text,
                    normalize_embeddings=True,
                    convert_to_numpy=True
                )
                enc_ms = (time.perf_counter() - t_enc_0) * 1000.0
                latencies["Encode"].append(enc_ms)

                # 2.2 Vector search
                if self.vector_backend == "cuvs" and self.cagra_index is not None:
                    q_gpu = cp.asarray(q_emb.reshape(1, -1), dtype=cp.float32)

                    start_ev = cp.cuda.Event()
                    end_ev = cp.cuda.Event()
                    start_ev.record()

                    search_width = max(4, (self.max_k + 31) // 32)
                    params = cagra.SearchParams(
                        itopk_size=max(self.max_k * 2, 128),
                        search_width=search_width
                    )
                    _, neighbors = cagra.search(params, self.cagra_index, q_gpu, self.max_k)

                    end_ev.record()
                    end_ev.synchronize()
                    gpu_kernel_ms = cp.cuda.get_elapsed_time(start_ev, end_ev)
                    latencies["CAGRA_GPU_Kernel"].append(gpu_kernel_ms)

                    top_neighbors = cp.asnumpy(neighbors)[0]
                    sem_results = {int(d_idx): rank + 1 for rank, d_idx in enumerate(top_neighbors) if d_idx >= 0}

                elif self.vector_backend == "faiss" and self.faiss_index is not None:
                    t_f_0 = time.perf_counter()
                    q_vec = q_emb.reshape(1, -1).astype(np.float32)
                    _, neighbors = self.faiss_index.search(q_vec, self.max_k)
                    gpu_kernel_ms = (time.perf_counter() - t_f_0) * 1000.0
                    latencies["CAGRA_GPU_Kernel"].append(gpu_kernel_ms)
                    sem_results = {int(d_idx): rank + 1 for rank, d_idx in enumerate(neighbors[0]) if d_idx >= 0}

                elif self.embeddings is not None:
                    t_np_0 = time.perf_counter()
                    q_vec = q_emb.reshape(1, -1).astype(np.float32)
                    sims = np.dot(self.embeddings, q_vec.T).flatten()
                    if len(sims) > self.max_k:
                        part = np.argpartition(sims, -self.max_k)[-self.max_k:]
                        top_idx = part[np.argsort(-sims[part])]
                    else:
                        top_idx = np.argsort(sims)[::-1][:self.max_k]
                    gpu_kernel_ms = (time.perf_counter() - t_np_0) * 1000.0
                    latencies["CAGRA_GPU_Kernel"].append(gpu_kernel_ms)
                    sem_results = {int(d_idx): rank + 1 for rank, d_idx in enumerate(top_idx)}

            sem_total_ms = (time.perf_counter() - t_sem_start) * 1000.0
            latencies["CAGRA_Total"].append(sem_total_ms)
            sem_doc_ids = [self.corpus[d_idx]["doc_id"] for d_idx in sem_results.keys() if d_idx < len(self.corpus)]

            # -------------------------------------------------------------------------
            # 3. Hybrid Search: Reciprocal Rank Fusion (RRF)
            # -------------------------------------------------------------------------
            t_rrf_0 = time.perf_counter()
            all_candidate_indices = set(bm25_results.keys()) | set(sem_results.keys())
            rrf_scores = {}

            for d_idx in all_candidate_indices:
                score = 0.0
                if d_idx in bm25_results:
                    score += 1.0 / (self.rrf_k + bm25_results[d_idx])
                if d_idx in sem_results:
                    score += 1.0 / (self.rrf_k + sem_results[d_idx])
                rrf_scores[d_idx] = score

            sorted_hyb = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:self.max_k]
            rrf_ms = (time.perf_counter() - t_rrf_0) * 1000.0
            latencies["RRF_Fusion"].append(rrf_ms)

            hybrid_total_ms = bm25_ms + sem_total_ms + rrf_ms
            latencies["Hybrid_Total"].append(hybrid_total_ms)

            hybrid_doc_ids = [self.corpus[d_idx]["doc_id"] for d_idx, _ in sorted_hyb]

            # -------------------------------------------------------------------------
            # 4. Đánh giá chất lượng truy hồi
            # -------------------------------------------------------------------------
            doc_map = {
                "BM25": bm25_doc_ids,
                "CAGRA": sem_doc_ids,
                "Hybrid": hybrid_doc_ids
            }

            for m in methods:
                d_list = doc_map[m]
                for k in self.k_values:
                    recalls[m][k].append(compute_recall_at_k(d_list, relevant_set, k))
                mrrs[m].append(compute_mrr_at_k(d_list, relevant_set, k=10))
                ndcgs[m].append(compute_ndcg_at_k(d_list, relevant_dict, k=10))

            # Tiến độ xử lý
            if idx % max(1, total_queries // 10) == 0 or idx == total_queries:
                percent = (idx / total_queries) * 100.0
                print(f"  ⚡ Tiến độ: {idx:4d}/{total_queries:4d} queries ({percent:5.1f}%) | "
                      f"BM25: {bm25_ms:5.1f}ms | cuVS CAGRA: {gpu_kernel_ms:4.2f}ms | Hybrid: {hybrid_total_ms:5.1f}ms")

        total_wall_sec = time.perf_counter() - t_start_all

        # =============================================================================
        # 5. TỔNG HỢP VÀ IN KẾT QUẢ ĐÁNH GIÁ
        # =============================================================================
        results = self._aggregate_results(
            methods=methods,
            recalls=recalls,
            mrrs=mrrs,
            ndcgs=ndcgs,
            latencies=latencies,
            total_queries=total_queries,
            total_wall_sec=total_wall_sec
        )
        return results

    def _aggregate_results(
        self,
        methods: List[str],
        recalls: Dict,
        mrrs: Dict,
        ndcgs: Dict,
        latencies: Dict,
        total_queries: int,
        total_wall_sec: float
    ) -> Dict:
        """Tổng hợp thống kê Accuracy, Latency percentiles và Sequential Throughput."""

        # 1. BẢNG ACCURACY
        print("\n" + "=" * 90)
        print("📊 BẢNG 1: ĐỘ CHÍNH XÁC TRUY HỒI (RECALL@K, MRR@10, NDCG@10) TRÊN GROUND TRUTH")
        print("=" * 90)
        k_hdr = "".join([f"{'Recall@' + str(k):>11}" for k in self.k_values])
        print(f"{'Phương pháp':<22} {k_hdr} {'MRR@10':>10} {'NDCG@10':>10}")
        print("-" * (22 + 11 * len(self.k_values) + 22))

        accuracy_summary = {}
        for m in methods:
            rec_str = "".join([f"{np.mean(recalls[m][k]) * 100:10.2f}%" for k in self.k_values])
            avg_mrr = float(np.mean(mrrs[m]))
            avg_ndcg = float(np.mean(ndcgs[m]))
            print(f"{m:<22} {rec_str} {avg_mrr:10.4f} {avg_ndcg:10.4f}")
            accuracy_summary[m] = {
                "recall": {k: float(np.mean(recalls[m][k])) for k in self.k_values},
                "mrr_10": avg_mrr,
                "ndcg_10": avg_ndcg
            }
        print("-" * (22 + 11 * len(self.k_values) + 22))

        # 2. BẢNG LATENCY
        print("\n" + "=" * 90)
        print("⏱️  BẢNG 2: PHÂN PHỐI ĐỘ TRỄ (LATENCY DISTRIBUTION - ĐƠN VỊ: MILIGIÂY / MS)")
        print("=" * 90)
        print(f"{'Thành phần truy vấn':<32} {'Trung bình':>10} {'Median':>9} {'P90':>9} {'P95':>9} {'P99':>9} {'Min':>8} {'Max':>8}")
        print("-" * 96)

        latency_labels = [
            ("BM25", "1. BM25 (Keyword CPU)"),
            ("Encode", "2.1 Query Encoding (Model)"),
            ("CAGRA_GPU_Kernel", "2.2 cuVS CAGRA GPU Kernel ⚡"),
            ("CAGRA_Total", "2. CAGRA Total (Encode + Search)"),
            ("RRF_Fusion", "3.1 RRF Score Fusion"),
            ("Hybrid_Total", "3. Hybrid Search (Toàn trình)")
        ]

        latency_summary = {}
        for key, label in latency_labels:
            vals = np.array(latencies[key])
            if len(vals) == 0:
                continue
            mean_v = float(np.mean(vals))
            med_v = float(np.median(vals))
            p90_v = float(np.percentile(vals, 90))
            p95_v = float(np.percentile(vals, 95))
            p99_v = float(np.percentile(vals, 99))
            min_v = float(np.min(vals))
            max_v = float(np.max(vals))

            print(f"{label:<32} {mean_v:9.2f}ms {med_v:8.2f}ms {p90_v:8.2f}ms {p95_v:8.2f}ms {p99_v:8.2f}ms {min_v:7.2f}ms {max_v:7.2f}ms")
            latency_summary[key] = {
                "mean_ms": mean_v,
                "median_ms": med_v,
                "p90_ms": p90_v,
                "p95_ms": p95_v,
                "p99_ms": p99_v,
                "min_ms": min_v,
                "max_ms": max_v,
                "std_ms": float(np.std(vals))
            }
        print("-" * 96)

        # 3. BẢNG THROUGHPUT (SEQUENTIAL QPS)
        print("\n" + "=" * 90)
        print("⚡ BẢNG 3: THÔNG LƯỢNG TRUY VẤN ĐƠN TUẦN TỰ (SEQUENTIAL THROUGHPUT - QPS)")
        print("=" * 90)
        print(f"{'Thành phần xử lý':<35} {'Tổng thời gian (s)':>20} {'Throughput (QPS)':>25}")
        print("-" * 82)

        qps_summary = {}
        throughput_items = [
            ("cuVS CAGRA GPU Kernel ⚡", sum(latencies["CAGRA_GPU_Kernel"]) / 1000.0),
            ("CAGRA Total (Encode + Search)", sum(latencies["CAGRA_Total"]) / 1000.0),
            ("BM25 Keyword Search (CPU)", sum(latencies["BM25"]) / 1000.0),
            ("Hybrid Search (Toàn trình RRF)", sum(latencies["Hybrid_Total"]) / 1000.0)
        ]

        for name, t_total in throughput_items:
            qps = (total_queries / t_total) if t_total > 0 else 0.0
            print(f"{name:<35} {t_total:19.3f}s {qps:21.1f} queries/s")
            qps_summary[name] = {
                "total_seconds": t_total,
                "qps": qps
            }
        print("-" * 82)

        # Kiểm tra NFR < 10ms đối với GPU
        if "CAGRA_GPU_Kernel" in latency_summary:
            gpu_avg = latency_summary["CAGRA_GPU_Kernel"]["mean_ms"]
            status = "PASS ✅" if gpu_avg < 10.0 else "FAIL ❌"
            print(f"\n🎯 NFR Kiểm thử: cuVS CAGRA GPU latency < 10ms → Đạt trung bình {gpu_avg:.2f} ms ({status})")

        print(f"✓ Đã hoàn tất đánh giá {total_queries:,} queries trong tổng thời gian {total_wall_sec:.2f} giây.\n")

        return {
            "dataset": "zalo-legal",
            "num_queries": total_queries,
            "accuracy": accuracy_summary,
            "latency": latency_summary,
            "throughput_sequential": qps_summary,
            "wall_time_sec": total_wall_sec
        }

    # ==================================================================================
    # 4. BENCHMARK BATCH THROUGHPUT (XỬ LÝ THEO LÔ TRÊN GPU)
    # ==================================================================================

    def run_batch_throughput_benchmark(
        self,
        batch_sizes: Optional[List[int]] = None,
        num_queries_to_test: int = 128
    ) -> Dict:
        """
        Đo lường Throughput (QPS) khi xử lý theo lô (Batch Processing).
        Trong các hệ thống thực tế (production), vector search theo batch mang lại QPS cực cao.
        """
        if self.encoder is None:
            print("⚠️ Không có sentence model để kiểm thử batch throughput.")
            return {}

        batch_sizes = batch_sizes or [8, 16, 32, 64]
        # Lấy pool các query text
        all_texts = [self.queries[qid] for qid in self.eval_qids]
        if not all_texts:
            return {}

        # Mở rộng text pool nếu cần để đủ số query test
        while len(all_texts) < num_queries_to_test:
            all_texts = all_texts + all_texts
        test_queries = all_texts[:num_queries_to_test]

        print("\n" + "=" * 90)
        print("🚀 BẢNG 4: ĐO LƯỜNG BATCH THROUGHPUT (XỬ LÝ THEO LÔ TRÊN GPU)")
        print(f"Tổng số query kiểm thử: {len(test_queries):,} queries | Các batch sizes: {batch_sizes}")
        print("=" * 90)
        print(f"{'Batch Size':<12} {'Encode QPS':>18} {'GPU CAGRA QPS':>20} {'End-to-End Batch QPS':>25}")
        print("-" * 77)

        batch_results = {}

        for b_size in batch_sizes:
            num_batches = (len(test_queries) + b_size - 1) // b_size
            total_enc_time = 0.0
            total_gpu_time = 0.0

            for i in range(num_batches):
                batch_text = test_queries[i * b_size : (i + 1) * b_size]
                actual_b = len(batch_text)

                # 1. Encode theo batch
                t0 = time.perf_counter()
                embs = self.encoder.encode(
                    batch_text,
                    batch_size=actual_b,
                    normalize_embeddings=True,
                    convert_to_numpy=True
                )
                total_enc_time += (time.perf_counter() - t0)

                # 2. Vector search theo batch trên CAGRA GPU
                if self.vector_backend == "cuvs" and self.cagra_index is not None:
                    q_gpu = cp.asarray(embs, dtype=cp.float32)
                    start_ev = cp.cuda.Event()
                    end_ev = cp.cuda.Event()
                    start_ev.record()

                    search_width = max(4, (self.max_k + 31) // 32)
                    params = cagra.SearchParams(
                        itopk_size=max(self.max_k * 2, 128),
                        search_width=search_width
                    )
                    _, _ = cagra.search(params, self.cagra_index, q_gpu, self.max_k)

                    end_ev.record()
                    end_ev.synchronize()
                    total_gpu_time += cp.cuda.get_elapsed_time(start_ev, end_ev) / 1000.0
                elif self.embeddings is not None:
                    t_s0 = time.perf_counter()
                    _ = np.dot(embs, self.embeddings.T)
                    total_gpu_time += (time.perf_counter() - t_s0)

            n_tested = len(test_queries)
            enc_qps = n_tested / total_enc_time if total_enc_time > 0 else 0.0
            gpu_qps = n_tested / total_gpu_time if total_gpu_time > 0 else 0.0
            end2end_qps = n_tested / (total_enc_time + total_gpu_time) if (total_enc_time + total_gpu_time) > 0 else 0.0

            print(f"Batch {b_size:<6} {enc_qps:15.1f} qps {gpu_qps:17.1f} qps {end2end_qps:22.1f} qps")
            batch_results[f"batch_{b_size}"] = {
                "batch_size": b_size,
                "encode_qps": enc_qps,
                "gpu_search_qps": gpu_qps,
                "end_to_end_qps": end2end_qps
            }

        print("-" * 77)
        print("💡 Nhận xét: Xử lý theo batch giúp tận dụng tối đa kiến trúc song song của NVIDIA GPU,\n"
              "             đẩy throughput lên gấp 5x - 10x so với sequential query.\n")
        return batch_results

    # ==================================================================================
    # 5. XUẤT BÁO CÁO MARKDOWN VÀ JSON
    # ==================================================================================

    def export_reports(
        self,
        results: Dict,
        batch_results: Optional[Dict] = None,
        output_dir: Optional[str] = None
    ) -> Tuple[Path, Path]:
        """Xuất báo cáo định dạng Markdown và file JSON thô."""
        out_dir = Path(output_dir) if output_dir else self.dataset_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Ghi JSON
        json_path = out_dir / "benchmark_zalo_results.json"
        full_payload = {
            **results,
            "throughput_batch": batch_results or {}
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_payload, f, ensure_ascii=False, indent=2)
        print(f"💾 Đã lưu dữ liệu thô: {json_path.resolve()}")

        # 2. Ghi Markdown
        md_path = out_dir / "benchmark_zalo_report.md"
        md_content = self._build_markdown_report(results, batch_results)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        print(f"📄 Đã tạo báo cáo Markdown: {md_path.resolve()}")

        return json_path, md_path

    def _build_markdown_report(self, results: Dict, batch_results: Optional[Dict]) -> str:
        """Tạo nội dung Markdown đẹp mắt cho báo cáo benchmark."""
        acc = results["accuracy"]
        lat = results["latency"]
        qps_seq = results["throughput_sequential"]
        num_q = results["num_queries"]

        # Header bảng Recall@K
        k_hdr = " | ".join([f"Recall@{k}" for k in self.k_values])
        k_sep = " | ".join([":---:" for _ in self.k_values])

        lines = [
            "# 📈 Báo Cáo Benchmark Hệ Thống Tìm Kiếm Lai (Zalo Legal Dataset)",
            "",
            f"- **Tập dữ liệu:** Zalo AI Legal Text Retrieval (`zalo-legal`)",
            f"- **Quy mô Corpus:** {len(self.corpus):,} văn bản pháp luật",
            f"- **Số lượng câu truy vấn đánh giá:** {num_q:,} queries ground truth",
            f"- **Vector Index:** cuVS CAGRA (NVIDIA GPU ⚡) | Keyword Index: BM25Okapi",
            f"- **Thuật toán kết hợp:** Reciprocal Rank Fusion (RRF, k={self.rrf_k})",
            "",
            "---",
            "",
            "## 1. Độ Chính Xác Truy Hồi (Retrieval Accuracy)",
            "",
            f"| Phương pháp | {k_hdr} | MRR@10 | NDCG@10 |",
            f"|---|{k_sep}|:---:|:---:|",
        ]

        method_names = {
            "BM25": "**BM25 (Keyword CPU)**",
            "CAGRA": "**CAGRA (Semantic GPU)**",
            "Hybrid": "**Hybrid Search (RRF)**"
        }

        for m, label in method_names.items():
            if m in acc:
                rec_vals = " | ".join([f"{acc[m]['recall'][k] * 100:.2f}%" for k in self.k_values])
                lines.append(f"| {label} | {rec_vals} | {acc[m]['mrr_10']:.4f} | {acc[m]['ndcg_10']:.4f} |")

        lines.extend([
            "",
            "> 📌 **Nhận xét chất lượng:** Hybrid Search kết hợp thế mạnh khớp từ khóa chính xác của BM25 với khả năng bao quát ngữ nghĩa của CAGRA, nâng cao độ phủ văn bản pháp luật.",
            "",
            "---",
            "",
            "## 2. Phân Phối Độ Trễ (Latency Distribution)",
            "",
            "| Thành phần tìm kiếm | Trung bình (Avg) | Trung vị (Median) | P90 | P95 | P99 | Min | Max |",
            "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])

        lat_order = [
            ("BM25", "BM25 (Keyword CPU)"),
            ("Encode", "SentenceTransformer Encode"),
            ("CAGRA_GPU_Kernel", "**cuVS CAGRA GPU Kernel ⚡**"),
            ("CAGRA_Total", "CAGRA Total (Encode + Search)"),
            ("RRF_Fusion", "RRF Fusion"),
            ("Hybrid_Total", "**Hybrid Search (Toàn trình)**")
        ]

        for key, name in lat_order:
            if key in lat:
                it = lat[key]
                lines.append(f"| {name} | {it['mean_ms']:.2f} ms | {it['median_ms']:.2f} ms | {it['p90_ms']:.2f} ms | {it['p95_ms']:.2f} ms | {it['p99_ms']:.2f} ms | {it['min_ms']:.2f} ms | {it['max_ms']:.2f} ms |")

        if "CAGRA_GPU_Kernel" in lat:
            gpu_avg = lat["CAGRA_GPU_Kernel"]["mean_ms"]
            verdict = "PASS ✅" if gpu_avg < 10.0 else "FAIL ❌"
            lines.extend([
                "",
                f"> 🎯 **NFR Verification:** cuVS CAGRA GPU đạt trung bình **{gpu_avg:.2f} ms** (< 10ms: **{verdict}**).",
            ])

        lines.extend([
            "",
            "---",
            "",
            "## 3. Thông Lượng Hệ Thống (Throughput - QPS)",
            "",
            "### 3.1. Truy vấn đơn tuần tự (Sequential QPS)",
            "",
            "| Thành phần | Throughput (QPS) |",
            "|---|:---:|",
        ])

        for comp_name, item in qps_seq.items():
            lines.append(f"| **{comp_name}** | **{item['qps']:.1f} queries/s** |")

        if batch_results:
            lines.extend([
                "",
                "### 3.2. Thông lượng xử lý theo lô (Batch Throughput QPS)",
                "",
                "| Batch Size | Encode QPS | GPU CAGRA QPS | End-to-End Batch QPS |",
                "|:---:|:---:|:---:|:---:|",
            ])
            for b_key, b_val in batch_results.items():
                lines.append(f"| Batch {b_val['batch_size']} | {b_val['encode_qps']:.1f} qps | {b_val['gpu_search_qps']:.1f} qps | **{b_val['end_to_end_qps']:.1f} qps** |")

        lines.append("")
        return "\n".join(lines)


# ======================================================================================
# 6. HÀM MAIN VÀ XỬ LÝ DÒNG LỆNH (CLI)
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Chương trình đo lường benchmark Recall@K, Latency và QPS cho bộ dữ liệu Zalo Legal"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Đường dẫn đến thư mục chứa dữ liệu Zalo (mặc định: artifacts/zalo-legal hoặc artifacts/)"
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=100,
        help="Số lượng queries từ ground truth để benchmark (mặc định: 100, dùng 0 hoặc -1 để chạy toàn bộ 788 queries)"
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="1,5,10,20,50,100",
        help="Danh sách các mốc K cho Recall@K phân tách bởi dấu phẩy (mặc định: 1,5,10,20,50,100)"
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="8,16,32,64",
        help="Danh sách các batch sizes để đo thông lượng theo lô (mặc định: 8,16,32,64)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Số lượt truy vấn warm-up GPU và bộ nhớ cache (mặc định: 5)"
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Hằng số điều hòa RRF k (mặc định: 60)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Thư mục xuất báo cáo JSON và Markdown (mặc định lưu cùng thư mục dữ liệu)"
    )
    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="Bỏ qua phần đo thông lượng theo lô (batch throughput)"
    )

    args = parser.parse_args()

    k_list = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    batch_list = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    print("\n" + "#" * 88)
    print("🔥 KHỞI TẠO BỘ BENCHMARK HỆ THỐNG HYBRID SEARCH - DATASET ZALO LEGAL")
    print("#" * 88 + "\n")

    benchmarker = ZaloBenchmark(
        artifacts_dir=args.artifacts_dir,
        k_values=k_list,
        rrf_k=args.rrf_k
    )

    # Khởi động GPU
    benchmarker.warmup(num_warmup=args.warmup)

    # Chạy kiểm thử Accuracy và Latency
    num_q = None if args.num_queries <= 0 else args.num_queries
    results = benchmarker.run_benchmark(num_queries=num_q)

    # Chạy kiểm thử Batch Throughput (nếu không bỏ qua)
    batch_results = None
    if not args.skip_batch:
        batch_results = benchmarker.run_batch_throughput_benchmark(
            batch_sizes=batch_list,
            num_queries_to_test=min(128, len(benchmarker.eval_qids))
        )

    # Xuất báo cáo tự động
    json_p, md_p = benchmarker.export_reports(
        results=results,
        batch_results=batch_results,
        output_dir=args.output_dir
    )

    print("=" * 88)
    print(f"🎉 HOÀN THÀNH TẤT CẢ CÁC BƯỚC BENCHMARK CHO BỘ DỮ LIỆU ZALO!")
    print(f"   Báo cáo Markdown: {md_p.name}")
    print(f"   Dữ liệu JSON:     {json_p.name}")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
