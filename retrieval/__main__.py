"""命令行入口：python -m retrieval [--host H] [--port P] [--data DIR] [--ledger FILE]

展墙状态（授权台账与签发成品）默认落在 ledger 同目录的 wall_state.json；
可用 --wall-state 显式指定。席位→版本分派可用环境变量 WALL_SEAT_MAP
（JSON，如 {"seat-a":"v2","seat-b":"v1"}）或 WALL_SEAT_REVERSE=1 反转。
"""

from __future__ import annotations

import argparse

from .server import run


def main() -> None:
    parser = argparse.ArgumentParser(description="版本化冻结库检索 + 虚拟展墙双案")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--data", default="data/frozen")
    parser.add_argument("--ledger", default="data/ledger.jsonl")
    parser.add_argument("--wall-state", default=None,
                        help="展墙授权/签发状态文件，默认与 ledger 同目录 wall_state.json")
    args = parser.parse_args()
    run(host=args.host, port=args.port, data_dir=args.data,
        ledger_path=args.ledger, wall_state_path=args.wall_state)


if __name__ == "__main__":
    main()
