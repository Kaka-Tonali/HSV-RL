from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from hsv_rl.cli import main as cli_main


def main(argv: Sequence[str] | None = None) -> None:
    cli_main(sys.argv[1:] if argv is None else argv, program_name="python main.py")


if __name__ == "__main__":
    main()
