"""命令行入口：python -m retrieval [--host H] [--port P] [--data DIR] [--ledger FILE]"""

from __future__ import annotations

import argparse

from .server import run


def main() -> None:
    parser = argparse.ArgumentParser(description="版本化冻结库检索服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--data", default="data/frozen")
    parser.add_argument("--ledger", default="data/ledger.jsonl")
    args = parser.parse_args()
    run(host=args.host, port=args.port, data_dir=args.data, ledger_path=args.ledger)


if __name__ == "__main__":
    main()
