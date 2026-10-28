"""
Giai đoạn 5: Đánh giá Toàn diện Dựa trên Ground Truth Qrels
Mục tiêu:
  1. Đánh giá độ chính xác truy hồi (Recall@K với K = 1, 5, 10, 20, 50, 100, MRR@10, NDCG@10)
  2. Đo lường phân phối độ trễ Latency (Avg, Median, P95, P99, Min, Max)
  3. Đo lường thông lượng Throughput (QPS - Queries Per Second)
  4. So sánh trực quan giữa 3 phương pháp:
     - BM25 (Keyword Search CPU)
     - cuVS CAGRA (Semantic Vector Search GPU)
     - Hybrid Search (BM25 + CAGRA với Reciprocal Rank Fusion RRF)
"""

import sys
import io
import time
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Set

# Fix encoding cho Windows / WSL console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Import core HybridSearchEngine
sys.path.insert(0, str(Path(__file__).parent))
from search_engine_module import HybridSearchEngine

try:
    import cupy as cp
    from cuvs.neighbors import cagra
    CUVS_AVAILABLE = True
except ImportError:
    CUVS_AVAILABLE = False


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Tính Discounted Cumulative Gain tại k"""
    r = np.asarray(relevances, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    return float(np.sum(r / np.log2(np.arange(2, r.size + 2))))


def ndcg_at_k(retrieved_ids: List[str], relevant_dict: Dict[str, int], k: int) -> float:
    """Tính Normalized Discounted Cumulative Gain tại k"""
    r = [relevant_dict.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    dcg = dcg_at_k(r, k)
    if dcg == 0.0:
        return 0.0
    ideal_r = sorted(relevant_dict.values(), reverse=True)
    idcg = dcg_at_k(ideal_r, k)
    return (dcg / idcg) if idcg > 0 else 0.0


def recall_at_k(retrieved_ids: List[str], relevant_set: Set[str], k: int) -> float:
    """Tính Recall@K: Tỷ lệ tài liệu liên quan được tìm thấy trong top K"""
    if not relevant_set:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_set)
    return hits / len(relevant_set)


def mrr_at_k(retrieved_ids: List[str], relevant_set: Set[str], k: int = 10) -> float:
    """Tính Mean Reciprocal Rank (MRR@K)"""
    for rank, doc_id in enumerate(retrieved_ids[:k], 1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


class QrelsEvaluator:
    """Thực hiện đánh giá toàn diện Recall@K, Latency và Throughput (QPS) từ qrels"""

    def __init__(self, engine: HybridSearchEngine, k_values: List[int] = None):
        self.engine = engine
        self.dataset_key = engine.dataset_key
        self.k_values = k_values or [1, 5, 10, 20, 50, 100]
        self.max_k = max(self.k_values)

        if not engine.queries or not engine.qrels:
            raise ValueError(
                f"Dataset [{self.dataset_key}] không có queries.pkl hoặc qrels.pkl để đánh giá!"
            )

        # Lấy danh sách các query id có trong qrels
        self.eval_qids = [qid for qid in engine.queries.keys() if qid in engine.qrels]
        print(f"✓ Đã sẵn sàng đánh giá ground truth với {len(self.eval_qids):,} queries từ qrels.")
        print(f"✓ Các mốc K đánh giá Recall@K: {self.k_values}")

    def warmup(self, num_warmup: int = 5):
        """Khởi động GPU và load cache trước khi đo lường thời gian"""
        print(f"\n🔥 Đang khởi động GPU ({num_warmup} queries warm-up)...")
        for i in range(min(num_warmup, len(self.eval_qids))):
            qid = self.eval_qids[i]
            qtext = self.engine.queries[qid]
            _ = self.engine.hybrid_search(qtext, top_k=self.max_k)
        print("✓ Khởi động GPU hoàn tất!\n")

    def run_evaluation(self, num_queries: int = None) -> Dict:
        """
        Chạy quy trình đánh giá:
          - Recall@K, MRR@10, NDCG@10
          - Latency (BM25, CAGRA Total, CAGRA GPU kernel, Hybrid RRF)
          - Throughput (QPS)
        """
        qids = self.eval_qids if (num_queries is None or num_queries <= 0) else self.eval_qids[:num_queries]
        total_eval = len(qids)

        print("=" * 85)
        print(f"BẮT ĐẦU ĐÁNH GIÁ TRUY HỒI TRÊN {total_eval:,} QUERIES GROUND TRUTH [{self.dataset_key}]")
        print("=" * 85)

        methods = ["BM25", "CAGRA", "Hybrid"]

        # Khởi tạo lưu trữ metrics chất lượng
        recalls = {m: {k: [] for k in self.k_values} for m in methods}
        mrrs = {m: [] for m in methods}
        ndcgs = {m: [] for m in methods}

        # Khởi tạo lưu trữ metrics độ trễ (latency tính bằng ms)
        latencies = {
            "BM25": [],
            "CAGRA_Total": [],
            "CAGRA_GPU": [],
            "Hybrid": []
        }

        # Timers tổng cho Throughput
        wall_start_total = time.perf_counter()
        t_bm25_total = 0.0
        t_sem_total = 0.0
        t_cagra_gpu_total = 0.0
        t_hybrid_total = 0.0

        for idx, qid in enumerate(qids, 1):
            query_text = self.engine.queries[qid]
            relevant_dict = self.engine.qrels[qid]
            relevant_set = set(relevant_dict.keys())

            # -------------------------------------------------------------
            # 1. BM25 (Keyword Search)
            # -------------------------------------------------------------
            t0 = time.perf_counter()
            kw_results = self.engine.keyword_search(query_text, top_k=self.max_k)
            t_kw_ms = (time.perf_counter() - t0) * 1000.0
            latencies["BM25"].append(t_kw_ms)
            t_bm25_total += t_kw_ms / 1000.0

            kw_doc_ids = [self.engine.corpus[d_idx]['doc_id'] for d_idx in kw_results.keys()]

            # -------------------------------------------------------------
            # 2. Semantic Search (SentenceTransformer + cuVS CAGRA GPU)
            # -------------------------------------------------------------
            sem_doc_ids = []
            sem_results = {}
            t0 = time.perf_counter()

            if self.engine.sentence_model and self.engine.vector_backend is not None:
                # 2.1 Encode query
                q_emb = self.engine.sentence_model.encode(
                    query_text,
                    normalize_embeddings=True,
                    convert_to_numpy=True
                )

                # 2.2 Search trên CAGRA GPU
                if CUVS_AVAILABLE and self.engine.cagra_index is not None:
                    q_emb_gpu = cp.asarray(q_emb.reshape(1, -1), dtype=cp.float32)

                    start_ev = cp.cuda.Event()
                    end_ev = cp.cuda.Event()
                    start_ev.record()

                    search_width = max(1, (self.max_k + 31) // 32)
                    search_params = cagra.SearchParams(
                        itopk_size=max(self.max_k, 64),
                        search_width=search_width
                    )
                    _, neighbors = cagra.search(
                        search_params,
                        self.engine.cagra_index,
                        q_emb_gpu,
                        self.max_k
                    )
                    end_ev.record()
                    end_ev.synchronize()

                    gpu_ms = cp.cuda.get_elapsed_time(start_ev, end_ev)
                    latencies["CAGRA_GPU"].append(gpu_ms)
                    t_cagra_gpu_total += gpu_ms / 1000.0

                    neighbors_cpu = cp.asnumpy(neighbors)[0]
                    sem_results = {int(doc_idx): rank + 1
                                   for rank, doc_idx in enumerate(neighbors_cpu)
                                   if doc_idx >= 0}
                elif self.engine.faiss_index is not None:
                    query_vec = q_emb.reshape(1, -1).astype(np.float32)
                    _, neighbors = self.engine.faiss_index.search(query_vec, self.max_k)
                    sem_results = {int(doc_idx): rank + 1
                                   for rank, doc_idx in enumerate(neighbors[0])
                                   if doc_idx >= 0}
                elif self.engine.embeddings is not None:
                    query_vec = q_emb.reshape(1, -1).astype(np.float32)
                    scores = np.dot(self.engine.embeddings, query_vec.T).flatten()
                    top_indices = np.argsort(scores)[::-1][:self.max_k]
                    sem_results = {int(d_idx): rank + 1 for rank, d_idx in enumerate(top_indices)}

                sem_doc_ids = [self.engine.corpus[d_idx]['doc_id']
                               for d_idx in sem_results.keys()
                               if d_idx < len(self.engine.corpus)]

            t_sem_ms = (time.perf_counter() - t0) * 1000.0
            latencies["CAGRA_Total"].append(t_sem_ms)
            t_sem_total += t_sem_ms / 1000.0

            # -------------------------------------------------------------
            # 3. Hybrid Search (RRF Fusion kết hợp cả hai nhánh)
            # -------------------------------------------------------------
            t_hyb_start = time.perf_counter()
            rrf_k = 60
            rrf_scores = {}
            all_candidate_indices = set(kw_results.keys()) | set(sem_results.keys())

            for d_idx in all_candidate_indices:
                score = 0.0
                if d_idx in kw_results:
                    score += 1.0 / (rrf_k + kw_results[d_idx])
                if d_idx in sem_results:
                    score += 1.0 / (rrf_k + sem_results[d_idx])
                rrf_scores[d_idx] = score

            sorted_hyb = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:self.max_k]
            hyb_doc_ids = [self.engine.corpus[d_idx]['doc_id'] for d_idx, _ in sorted_hyb]

            # Thời gian hybrid = thời gian BM25 + thời gian Semantic + thời gian RRF Fusion
            fusion_ms = (time.perf_counter() - t_hyb_start) * 1000.0
            t_hybrid_ms = t_kw_ms + t_sem_ms + fusion_ms
            latencies["Hybrid"].append(t_hybrid_ms)
            t_hybrid_total += t_hybrid_ms / 1000.0

            # -------------------------------------------------------------
            # 4. Tính toán Metrics (Recall@K, MRR@10, NDCG@10)
            # -------------------------------------------------------------
            retrieved_map = {
                "BM25": kw_doc_ids,
                "CAGRA": sem_doc_ids,
                "Hybrid": hyb_doc_ids
            }

            for m in methods:
                docs = retrieved_map[m]
                for k in self.k_values:
                    recalls[m][k].append(recall_at_k(docs, relevant_set, k))
                mrrs[m].append(mrr_at_k(docs, relevant_set, k=10))
                ndcgs[m].append(ndcg_at_k(docs, relevant_dict, k=10))

            if idx % max(10, total_eval // 10) == 0 or idx == total_eval:
                print(f"  - Tiến độ đánh giá: {idx:,}/{total_eval:,} queries ({(idx/total_eval)*100:.1f}%)")

        total_wall_sec = time.perf_counter() - wall_start_total

        # =================================================================
        # BẢNG 1: ĐÁNH GIÁ CHẤT LƯỢNG TRUY HỒI (RECALL@K, MRR@10, NDCG@10)
        # =================================================================
        print("\n" + "=" * 85)
        print("📊 BẢNG 1: ĐỘ CHÍNH XÁC TRUY HỒI THEO GROUND TRUTH QRELS")
        print("=" * 85)

        # Header động theo các giá trị k
        k_headers = "".join([f"{'Recall@' + str(k):>11}" for k in self.k_values])
        print(f"{'Phương pháp':<20} {k_headers} {'MRR@10':>10} {'NDCG@10':>10}")
        print("-" * (20 + 11 * len(self.k_values) + 21))

        results_summary = {}
        for m in methods:
            rec_strs = "".join([f"{np.mean(recalls[m][k]) * 100:10.2f}%" for k in self.k_values])
            avg_mrr = np.mean(mrrs[m])
            avg_ndcg = np.mean(ndcgs[m])
            print(f"{m:<20} {rec_strs} {avg_mrr:10.4f} {avg_ndcg:10.4f}")
            results_summary[m] = {
                "recall": {k: float(np.mean(recalls[m][k])) for k in self.k_values},
                "mrr_10": float(avg_mrr),
                "ndcg_10": float(avg_ndcg)
            }
        print("-" * (20 + 11 * len(self.k_values) + 21))

        # =================================================================
        # BẢNG 2: PHÂN PHỐI ĐỘ TRỄ (LATENCY BENCHMARK - đơn vị ms)
        # =================================================================
        print("\n" + "=" * 85)
        print("⏱️  BẢNG 2: ĐO LƯỜNG ĐỘ TRỄ (LATENCY DISTRIBUTION - ĐƠN VỊ: MS)")
        print("=" * 85)
        print(f"{'Thành phần':<32} {'Trung bình':>11} {'Trung vị':>10} {'P95':>10} {'P99':>10} {'Min':>9} {'Max':>9}")
        print("-" * 95)

        latency_summary = {}
        labels = {
            "BM25": "1. BM25 (Keyword CPU)",
            "CAGRA_Total": "2. CAGRA Total (Encode + Search)",
            "CAGRA_GPU": "   ↳ cuVS CAGRA (GPU Only ⚡)",
            "Hybrid": "3. Hybrid Search (BM25 + CAGRA)"
        }

        for key, label in labels.items():
            vals = np.array(latencies[key])
            if len(vals) == 0:
                continue
            avg_v = np.mean(vals)
            med_v = np.median(vals)
            p95_v = np.percentile(vals, 95)
            p99_v = np.percentile(vals, 99)
            min_v = np.min(vals)
            max_v = np.max(vals)
            print(f"{label:<32} {avg_v:10.2f} {med_v:10.2f} {p95_v:10.2f} {p99_v:10.2f} {min_v:9.2f} {max_v:9.2f}")
            latency_summary[key] = {
                "avg_ms": float(avg_v),
                "median_ms": float(med_v),
                "p95_ms": float(p95_v),
                "p99_ms": float(p99_v),
                "min_ms": float(min_v),
                "max_ms": float(max_v)
            }
        print("-" * 95)

        # =================================================================
        # BẢNG 3: THÔNG LƯỢNG HỆ THỐNG (THROUGHPUT - QPS)
        # =================================================================
        print("\n" + "=" * 85)
        print("⚡ BẢNG 3: THÔNG LƯỢNG XỬ LÝ (THROUGHPUT - QUERIES PER SECOND - QPS)")
        print("=" * 85)
        print(f"{'Phương pháp':<32} {'Tổng thời gian (s)':>20} {'Throughput (QPS)':>20}")
        print("-" * 75)

        qps_data = [
            ("BM25 (Keyword Search)", t_bm25_total),
            ("CAGRA Total (Encode + GPU)", t_sem_total),
            ("cuVS CAGRA (GPU Kernel Only ⚡)", t_cagra_gpu_total),
            ("Hybrid Search (Toàn trình RRF)", t_hybrid_total)
        ]

        qps_summary = {}
        for name, t_total in qps_data:
            qps = (total_eval / t_total) if t_total > 0 else 0.0
            print(f"{name:<32} {t_total:19.2f}s {qps:18.1f} qps")
            qps_summary[name] = {"total_sec": float(t_total), "qps": float(qps)}
        print("-" * 75)

        # Kiểm tra NFR < 10ms đối với GPU
        if "CAGRA_GPU" in latency_summary:
            cagra_avg = latency_summary["CAGRA_GPU"]["avg_ms"]
            print(f"\n🎯 NFR Kiểm thử: cuVS CAGRA GPU search < 10ms → Đạt {cagra_avg:.2f} ms ({'PASS ✅' if cagra_avg < 10 else 'FAIL ❌'})")

        print(f"✓ Đã hoàn tất đánh giá toàn diện {total_eval:,} queries trong {total_wall_sec:.2f} giây.\n")

        return {
            "accuracy": results_summary,
            "latency": latency_summary,
            "throughput": qps_summary,
            "num_queries": total_eval,
            "dataset": self.dataset_key
        }


def main():
    parser = argparse.ArgumentParser(
        description="Đánh giá toàn diện Hybrid Search với Qrels (Recall@K, Latency, Throughput QPS)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="zalo-legal",
        choices=["zalo-legal", "zalo", "nq-vn", "nq"],
        help="Chọn bộ dữ liệu (mặc định: zalo-legal)"
    )
    parser.add_argument(
        "--num_queries",
        type=int,
        default=100,
        help="Số lượng queries từ qrels để đánh giá (mặc định: 100, nhập 0 hoặc -1 để chạy toàn bộ qrels)"
    )
    parser.add_argument(
        "--k_values",
        type=str,
        default="1,5,10,20,50,100",
        help="Danh sách các mốc K cho Recall@K, phân tách bởi dấu phẩy (mặc định: 1,5,10,20,50,100)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Số lượt truy vấn warm-up GPU (mặc định: 5)"
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="artifacts",
        help="Thư mục chứa artifacts (mặc định: artifacts)"
    )
    args = parser.parse_args()

    canonical_key = "zalo-legal" if "zalo" in args.dataset.lower() else "nq-vn"
    k_list = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    print(f"\n🚀 Khởi động Đánh giá Ground Truth Qrels trên [{canonical_key}]")
    engine = HybridSearchEngine(dataset_key=canonical_key, artifacts_dir=args.artifacts_dir)

    evaluator = QrelsEvaluator(engine, k_values=k_list)
    evaluator.warmup(num_warmup=args.warmup)

    num_q = None if args.num_queries <= 0 else args.num_queries
    evaluator.run_evaluation(num_queries=num_q)


if __name__ == "__main__":
    main()
