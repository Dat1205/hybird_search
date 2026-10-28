"""
Giai đoạn 4: Demo Hybrid Search Engine (CLI & Interactive)
Mục tiêu:
  - Cung cấp giao diện chạy demo tìm kiếm lai cho cả 2 bộ dữ liệu:
      python src/3_search_engine.py --dataset zalo-legal
      python src/3_search_engine.py --dataset nq-vn
  - Hỗ trợ truyền câu truy vấn qua --query hoặc vào chế độ tương tác (interactive)
"""

import sys
import io
import argparse
from pathlib import Path

# Fix encoding cho Windows / WSL console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Import core HybridSearchEngine
sys.path.insert(0, str(Path(__file__).parent))
from search_engine_module import HybridSearchEngine


SAMPLE_QUERIES = {
    "zalo-legal": [
        "thời hạn của hợp đồng lao động xác định thời hạn",
        "mức phạt khi vi phạm nồng độ cồn khi điều khiển ô tô",
        "điều kiện để được cấp giấy chứng nhận quyền sử dụng đất",
        "quy định về thời gian nghỉ thai sản của lao động nữ"
    ],
    "nq-vn": [
        "thủ đô của Việt Nam là gì",
        "ai là người đầu tiên đặt chân lên mặt trăng",
        "núi cao nhất thế giới nằm ở quốc gia nào",
        "trái đất quay quanh mặt trời mất bao lâu"
    ]
}


def main():
    parser = argparse.ArgumentParser(description="Demo Hệ thống Tìm kiếm lai (Hybrid Search) tiếng Việt")
    parser.add_argument(
        "--dataset",
        type=str,
        default="zalo-legal",
        choices=["zalo-legal", "zalo", "nq-vn", "nq"],
        help="Chọn bộ dữ liệu: zalo-legal hoặc nq-vn (mặc định: zalo-legal)"
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Câu truy vấn cần tìm kiếm (nếu bỏ trống sẽ chạy các câu mẫu rồi vào chế độ tương tác)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Số lượng kết quả cần lấy (mặc định: 5)"
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="artifacts",
        help="Thư mục chứa artifacts (mặc định: artifacts)"
    )
    args = parser.parse_args()

    canonical_key = "zalo-legal" if "zalo" in args.dataset.lower() else "nq-vn"
    engine = HybridSearchEngine(dataset_key=canonical_key, artifacts_dir=args.artifacts_dir)

    # Nếu người dùng truyền query cụ thể
    if args.query:
        results = engine.hybrid_search(args.query, top_k=args.top_k)
        engine.print_results(results, args.query)
        return

    # Nếu không, chạy câu truy vấn mẫu
    sample_list = SAMPLE_QUERIES.get(canonical_key, [])
    print(f"\n🚀 Đang chạy thử nghiệm {len(sample_list)} câu truy vấn mẫu trên [{canonical_key}]:")
    for q in sample_list:
        results = engine.hybrid_search(q, top_k=args.top_k)
        engine.print_results(results, q)

    # Chế độ tương tác
    print("\n" + "=" * 85)
    print(f"💬 CHẾ ĐỘ TÌM KIẾM TƯƠNG TÁC (Dataset: {canonical_key})")
    print("Nhập câu truy vấn của bạn (hoặc gõ 'exit' / 'quit' để thoát):")
    print("=" * 85)

    try:
        while True:
            user_input = input("\nNhập truy vấn > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Tạm biệt!")
                break
            results = engine.hybrid_search(user_input, top_k=args.top_k)
            engine.print_results(results, user_input)
    except (KeyboardInterrupt, EOFError):
        print("\nĐã thoát chế độ tìm kiếm.")


if __name__ == "__main__":
    main()
