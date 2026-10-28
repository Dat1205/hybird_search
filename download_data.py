"""
Script tải các bộ dữ liệu tiếng Việt (BEIR/MTEB) từ GreenNode:
  1. GreenNode/zalo-ai-legal-text-retrieval-vn (Zalo Legal Text Retrieval)
  2. GreenNode/nq-vn (Natural Questions Vietnamese)
"""

from datasets import load_dataset

def main():
    print("=" * 60)
    print("1. Tải bộ dữ liệu Zalo Legal Text Retrieval (zalo-legal)")
    print("=" * 60)
    zalo_corpus = load_dataset("GreenNode/zalo-ai-legal-text-retrieval-vn", "corpus")
    zalo_queries = load_dataset("GreenNode/zalo-ai-legal-text-retrieval-vn", "queries")
    zalo_qrels = load_dataset("GreenNode/zalo-ai-legal-text-retrieval-vn", "qrels")
    print(f"✓ Zalo Legal Corpus:  {zalo_corpus}")
    print(f"✓ Zalo Legal Queries: {zalo_queries}")
    print(f"✓ Zalo Legal Qrels:   {zalo_qrels}")

    print("\n" + "=" * 60)
    print("2. Tải bộ dữ liệu Natural Questions Vietnamese (nq-vn)")
    print("=" * 60)
    nq_corpus = load_dataset("GreenNode/nq-vn", "corpus")
    nq_queries = load_dataset("GreenNode/nq-vn", "queries")
    nq_qrels = load_dataset("GreenNode/nq-vn", "qrels")
    print(f"✓ NQ-VN Corpus:  {nq_corpus}")
    print(f"✓ NQ-VN Queries: {nq_queries}")
    print(f"✓ NQ-VN Qrels:   {nq_qrels}")

    print("\n✓ Đã tải hoàn tất dữ liệu!")
    print("\nBước tiếp theo:")
    print("  1. Tiền xử lý dữ liệu:  python src/1_data_prep.py --dataset zalo-legal")
    print("  2. Xây dựng chỉ mục:   python src/2_build_index.py --dataset zalo-legal")
    print("  3. Thử nghiệm tìm kiếm: python src/3_search_engine.py --dataset zalo-legal")
    print("  4. Đo lường hiệu năng:  python src/4_benchmark.py --dataset zalo-legal")


if __name__ == "__main__":
    main()
