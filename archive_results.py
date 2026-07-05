"""Archive the current results folder after a completed experiment run."""

from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime

from config import Config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="results_final_Wrisk4p5",
                        help="Archive directory name under the code folder.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite the archive directory if it already exists.")
    args = parser.parse_args()

    src = Config.RESULTS_DIR
    dst = os.path.join(Config.CODE_DIR, args.name)
    if os.path.exists(dst):
        if not args.overwrite:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dst = os.path.join(Config.CODE_DIR, f"{args.name}_{stamp}")
        else:
            shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"Archived results:\n  from: {src}\n  to:   {dst}")


if __name__ == "__main__":
    main()
