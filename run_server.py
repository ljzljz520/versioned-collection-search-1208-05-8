"""隔离模式（python -I）下的服务启动器：把工作区加入 sys.path 后转交包入口。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
