"""
Giai đoạn 3: Xây dựng Chỉ mục & Lưu trữ vật lý (BM25 + CAGRA / FAISS)
Mục tiêu:
  - Tạo BM25 index cho keyword search
  - Tạo Dense Embeddings bằng SentenceTransformer (GPU)
  - Xây dựng CAGRA GPU index (cuVS) hoặc FAISS index
  - Hỗ trợ lưu trữ theo từng dataset: artifacts/{dataset_key}/
"""

import sys
import io
import time
import pickle
import argparse
import numpy as np
from pathlib import Path

# Fix encoding cho Windows / WSL console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ─── Phát hiện backend vector search ──────────────────────────────────────────
BACKEND = "cpu"

try:
    import cupy as cp
    from cuvs.neighbors import cagra
    BACKEND = "cuvs"
    print("[backend] cuVS CAGRA (GPU) - Sẵn sàng ⚡")
except ImportError as e:
    print(f"[backend] cuVS không khả dụng: {e}")
except Exception as e:
    print(f"[backend] cuVS thông báo: {e}")

if BACKEND == "cpu":
    try:
        import faiss
        if faiss.get_num_gpus() > 0:
            BACKEND = "faiss_gpu"
            print("[backend] FAISS GPU - Sẵn sàng")
        else:
            BACKEND = "faiss_cpu"
            print("[backend] FAISS CPU - Sẵn sàng")
    except ImportError:
        print("[backend] Không có cuVS / FAISS. Sử dụng numpy brute-force fallback.")


def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False):
    """Xây dựng FAISS IndexFlatIP (inner product / cosine similarity đã normalize)"""
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(embeddings)
    return index


def save_faiss_index(index, path: str, use_gpu: bool = False):
    """Lưu FAISS index ra file"""
    import faiss
    if use_gpu:
        index = faiss.index_gpu_to_cpu(index)
    faiss.write_index(index, path)


def build_indices(dataset_key: str, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 128, artifacts_base: str = "artifacts"):
    canonical_key = "zalo-legal" if "zalo" in dataset_key.lower() else "nq-vn"
    dataset_dir = Path(artifacts_base) / canonical_key

    print("=" * 65)
    print(f"Giai đoạn 3: Xây dựng Chỉ mục cho [{canonical_key}]")
    print(f"Thư mục artifacts: {dataset_dir}")
    print("=" * 65)

    # 1. Tải dữ liệu đã tiền xử lý
    corpus_path = dataset_dir / "corpus.pkl"
    if not corpus_path.exists():
        print(f"❌ Không tìm thấy {corpus_path}!")
        print(f"   Vui lòng chạy: python src/1_data_prep.py --dataset {canonical_key}")
        sys.exit(1)

    print("\nBước 1: Tải dữ liệu tiền xử lý")
    with open(corpus_path, "rb") as f:
        data = pickle.load(f)

    corpus = data["corpus"]
    tokenized_corpus = data["tokenized_corpus"]
    num_docs = len(corpus)
    print(f"  ✓ Đã tải {num_docs:,} văn bản")

    # 2. Xây dựng BM25 Index
    print("\nBước 2: Xây dựng BM25 Index (CPU)")
    t0 = time.perf_counter()
    from rank_bm25 import BM25Okapi
    bm25_model = BM25Okapi(tokenized_corpus)
    bm25_time = time.perf_counter() - t0
    print(f"  ✓ Xây dựng BM25 hoàn tất trong {bm25_time:.2f}s")

    bm25_path = dataset_dir / "bm25_model.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  ✓ Đã lưu BM25 index: {bm25_path} ({bm25_path.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Tạo Dense Embeddings
    print("\nBước 3: Tạo Dense Embeddings")
    from sentence_transformers import SentenceTransformer
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    print(f"  - Model:  {model_name}")
    print(f"  - Device: {device}")
    print(f"  - Batch size: {batch_size}")

    model = SentenceTransformer(model_name, device=device)

    # Lưu model_name để search engine tự động load đúng model
    with open(dataset_dir / "model_name.txt", "w", encoding="utf-8") as f:
        f.write(model_name.strip())

    texts = [item.get("full_text") or item.get("text", "") for item in corpus]
    print(f"  - Đang mã hóa {len(texts):,} văn bản thành dense vectors...")
    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
        batch_size=batch_size
    )
    embeddings = embeddings.astype(np.float32)
    encode_time = time.perf_counter() - t0
    print(f"  ✓ Mã hóa xong trong {encode_time:.2f}s (tốc độ: {len(texts)/encode_time:.1f} docs/s)")
    print(f"  ✓ Embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")

    emb_path = dataset_dir / "embeddings.npy"
    np.save(emb_path, embeddings)
    print(f"  ✓ Đã lưu embeddings: {emb_path} ({emb_path.stat().st_size / (1024*1024):.2f} MB)")

    # 4. Xây dựng Vector Index
    if BACKEND == "cuVS":
        pass
    if BACKEND == "cuvs":
        print("\nBước 4: Xây dựng CAGRA Index (cuVS GPU ⚡)")
        t0 = time.perf_counter()
        embeddings_gpu = cp.asarray(embeddings)
        index_params = cagra.IndexParams(
            metric="inner_product",
            build_algo="nn_descent",
            graph_degree=64,
            intermediate_graph_degree=128
        )
        cagra_idx = cagra.build(index_params, embeddings_gpu)
        cagra_time = time.perf_counter() - t0
        print(f"  ✓ Xây dựng CAGRA index xong trong {cagra_time:.2f}s")

        cagra_path = str(dataset_dir / "cagra_index.bin")
        cagra.save(cagra_path, cagra_idx)
        print(f"  ✓ Đã lưu CAGRA index: {cagra_path} ({Path(cagra_path).stat().st_size / (1024*1024):.2f} MB)")

    elif BACKEND in ("faiss_gpu", "faiss_cpu"):
        use_gpu = (BACKEND == "faiss_gpu")
        label = "FAISS GPU" if use_gpu else "FAISS CPU"
        print(f"\nBước 4: Xây dựng {label} Index")
        t0 = time.perf_counter()
        faiss_idx = build_faiss_index(embeddings, use_gpu=use_gpu)
        faiss_time = time.perf_counter() - t0
        print(f"  ✓ Xây dựng {label} index xong trong {faiss_time:.2f}s ({faiss_idx.ntotal:,} vectors)")

        faiss_path = str(dataset_dir / "faiss_index.bin")
        save_faiss_index(faiss_idx, faiss_path, use_gpu=use_gpu)
        print(f"  ✓ Đã lưu {label} index: {faiss_path} ({Path(faiss_path).stat().st_size / (1024*1024):.2f} MB)")

    else:
        print("\n⚠️  Bước 4: Không có GPU vector backend. Sẽ dùng numpy cosine similarity khi tìm kiếm.")

    print("\n" + "=" * 65)
    print(f"✓ Hoàn thành Giai đoạn 3 cho [{canonical_key}]!")
    print("=" * 65)
    print(f"\nCác file trong {dataset_dir}:")
    for f in sorted(dataset_dir.glob("*")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:<25} {size_mb:7.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Xây dựng BM25 & Dense Index cho Hybrid Search")
    parser.add_argument(
        "--dataset",
        type=str,
        default="zalo-legal",
        choices=["zalo-legal", "zalo", "nq-vn", "nq"],
        help="Chọn bộ dữ liệu (mặc định: zalo-legal)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bkai-foundation-models/vietnamese-bi-encoder",
        help="Model SentenceTransformer tạo embedding (mặc định: bkai-foundation-models/vietnamese-bi-encoder)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size mã hóa embedding (mặc định: 128)"
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="artifacts",
        help="Thư mục lưu artifacts (mặc định: artifacts)"
    )
    args = parser.parse_args()

    build_indices(
        dataset_key=args.dataset,
        model_name=args.model,
        batch_size=args.batch_size,
        artifacts_base=args.artifacts_dir
    )


if __name__ == "__main__":
    main()
