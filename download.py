"""Download the NavGPT-2 R2R archive parts."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    snapshot_download(
        repo_id="ZGZzz/NavGPT-R2R",
        repo_type="dataset",
        allow_patterns="R2R.zip.*",
        local_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
