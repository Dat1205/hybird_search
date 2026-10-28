"""
Giai đoạn 2: Thu thập và Tiền xử lý dữ liệu tiếng Việt (BEIR / MTEB)
Mục tiêu:
  - Tải dữ liệu từ HuggingFace (corpus, queries, qrels)
  - Hỗ trợ 2 bộ dữ liệu:
      1. 'zalo-legal': GreenNode/zalo-ai-legal-text-retrieval-vn
      2. 'nq-vn':      GreenNode/nq-vn
  - Tiền xử lý văn bản tiếng Việt & tạo tokens cho BM25
  - Lưu vào artifacts/{dataset_key}/ (corpus.pkl, queries.pkl, qrels.pkl)
"""

import sys
import io
import re
import pickle
import argparse
from pathlib import Path
from datasets import load_dataset

# Fix encoding cho Windows / WSL console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

DATASET_MAP = {
    "zalo-legal": "GreenNode/zalo-ai-legal-text-retrieval-vn",
    "zalo": "GreenNode/zalo-ai-legal-text-retrieval-vn",
    "nq-vn": "GreenNode/nq-vn",
    "nq": "GreenNode/nq-vn",
}


def preprocess_text(text: str):
    """
    Tiền xử lý văn bản tiếng Việt cho keyword search (BM25):
      - Chuyển chữ thường
      - Tách từ bằng Unicode word tokens (giữ lại ký tự tiếng Việt có dấu)
    """
    if not text:
        return []
    text = text.lower()
    tokens = re.findall(r'\w+', text, re.UNICODE)
    return tokens


def get_dataset_split(ds_dict):
    """Lấy split phù hợp từ DatasetDict (thường là 'test' cho BEIR evaluation)"""
    if "test" in ds_dict:
        return ds_dict["test"]
    elif "train" in ds_dict:
        return ds_dict["train"]
    elif "corpus" in ds_dict:
        return ds_dict["corpus"]
    first_split = list(ds_dict.keys())[0]
    return ds_dict[first_split]


def prepare_dataset(dataset_key: str, limit: int = None, output_base: str = "artifacts"):
    canonical_key = "zalo-legal" if "zalo" in dataset_key.lower() else "nq-vn"
    repo_id = DATASET_MAP[canonical_key]

    print("=" * 65)
    print(f"Bước 1: Tải bộ dữ liệu [{canonical_key}] từ HuggingFace")
    print(f"        Repo: {repo_id}")
    if limit:
        print(f"        Giới hạn xử lý: {limit:,} documents")
    print("=" * 65)

    # 1. Tải corpus, queries, qrels
    print("\n[1/3] Đang tải corpus...")
    raw_corpus_ds = load_dataset(repo_id, "corpus")
    corpus_split = get_dataset_split(raw_corpus_ds)
    total_raw_docs = len(corpus_split)
    print(f"  ✓ Đã tải corpus split ({total_raw_docs:,} documents)")

    print("\n[2/3] Đang tải queries...")
    try:
        raw_queries_ds = load_dataset(repo_id, "queries")
        queries_split = get_dataset_split(raw_queries_ds)
        print(f"  ✓ Đã tải queries split ({len(queries_split):,} queries)")
    except Exception as e:
        print(f"  ⚠️  Không tải được queries ({e})")
        queries_split = []

    print("\n[3/3] Đang tải qrels...")
    try:
        raw_qrels_ds = load_dataset(repo_id, "qrels")
        qrels_split = get_dataset_split(raw_qrels_ds)
        print(f"  ✓ Đã tải qrels split ({len(qrels_split):,} pairs)")
    except Exception as e:
        print(f"  ⚠️  Không tải được qrels ({e})")
        qrels_split = []

    # 2. Tiền xử lý Corpus
    print("\n" + "=" * 65)
    print("Bước 2: Tiền xử lý văn bản & Tokenize cho BM25")
    print("=" * 65)

    num_docs = min(limit, total_raw_docs) if limit else total_raw_docs
    corpus = []
    tokenized_corpus = []
    id_to_idx = {}

    log_step = max(1000, num_docs // 10)
    for i in range(num_docs):
        item = corpus_split[i]
        doc_id = str(item.get("id") or item.get("_id") or i)
        title = (item.get("title") or "").strip()
        text = (item.get("text") or "").strip()
        full_text = f"{title} {text}".strip() if title else text

        corpus.append({
            "idx": i,
            "doc_id": doc_id,
            "title": title,
            "text": text,
            "full_text": full_text
        })
        id_to_idx[doc_id] = i

        tokens = preprocess_text(full_text)
        tokenized_corpus.append(tokens)

        if (i + 1) % log_step == 0 or (i + 1) == num_docs:
            print(f"  - Đã xử lý {i + 1:,}/{num_docs:,} văn bản ({(i + 1) / num_docs * 100:.1f}%)")

    # 3. Tiền xử lý Queries & Qrels
    queries = {}
    for item in queries_split:
        qid = str(item.get("id") or item.get("_id"))
        qtext = (item.get("text") or "").strip()
        queries[qid] = qtext

    qrels = {}
    for item in qrels_split:
        qid = str(item.get("query-id") or item.get("query_id") or item.get("id"))
        cid = str(item.get("corpus-id") or item.get("corpus_id"))
        score = int(item.get("score", 1))
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][cid] = score

    # 4. Lưu ra artifacts/{dataset_key}
    output_dir = Path(output_base) / canonical_key
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"Bước 3: Lưu dữ liệu đã xử lý vào {output_dir}/")
    print("=" * 65)

    corpus_file = output_dir / "corpus.pkl"
    with open(corpus_file, "wb") as f:
        pickle.dump({
            "corpus": corpus,
            "tokenized_corpus": tokenized_corpus,
            "id_to_idx": id_to_idx,
            "dataset_key": canonical_key,
            "total_docs": len(corpus)
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  ✓ Đã lưu corpus:  {corpus_file} ({corpus_file.stat().st_size / (1024*1024):.2f} MB)")

    if queries:
        queries_file = output_dir / "queries.pkl"
        with open(queries_file, "wb") as f:
            pickle.dump(queries, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  ✓ Đã lưu queries: {queries_file} ({len(queries):,} câu hỏi)")

    if qrels:
        qrels_file = output_dir / "qrels.pkl"
        with open(qrels_file, "wb") as f:
            pickle.dump(qrels, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  ✓ Đã lưu qrels:   {qrels_file} ({len(qrels):,} queries có ground truth)")

    avg_tokens = sum(len(t) for t in tokenized_corpus) / max(1, len(tokenized_corpus))
    print("\nThống kê tổng kết:")
    print(f"  - Tập dữ liệu:        {canonical_key} ({repo_id})")
    print(f"  - Số lượng documents: {len(corpus):,}")
    print(f"  - Tokens trung bình:  {avg_tokens:.1f} tokens/doc")
    print(f"  - Số câu queries:     {len(queries):,}")
    print(f"  - Số qrels đánh giá:  {len(qrels):,}")
    print(f"\n✓ Hoàn thành tiền xử lý dữ liệu cho [{canonical_key}]!\n")


def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu tiếng Việt cho Hybrid Search")
    parser.add_argument(
        "--dataset",
        type=str,
        default="zalo-legal",
        choices=["zalo-legal", "zalo", "nq-vn", "nq"],
        help="Chọn bộ dữ liệu: zalo-legal hoặc nq-vn (mặc định: zalo-legal)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số văn bản xử lý (mặc định: None - xử lý toàn bộ)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="artifacts",
        help="Thư mục lưu artifacts (mặc định: artifacts/)"
    )
    args = parser.parse_args()

    prepare_dataset(
        dataset_key=args.dataset,
        limit=args.limit,
        output_base=args.output_dir
    )


if __name__ == "__main__":
    main()
