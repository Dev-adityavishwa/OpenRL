"""Upload this project folder to a Hugging Face Docker Space.

Usage (PowerShell example):
  $env:HF_TOKEN = "hf_xxx"
  python upload_to_hf_space.py --repo-id <username>/<space_name>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload current project to a Hugging Face Space")
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo id, for example: username/space-name")
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private if it does not exist",
    )
    parser.add_argument(
        "--message",
        default="Upload project to Hugging Face Space",
        help="Commit message used on the Hub",
    )
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        raise SystemExit("HF token missing. Set HF_TOKEN (or HUGGINGFACEHUB_API_TOKEN) and retry.")

    api = HfApi(token=token)

    # Create the Space if it doesn't exist yet.
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        private=args.private,
        space_sdk="docker",
        exist_ok=True,
    )

    root = Path(__file__).resolve().parent
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=str(root),
        commit_message=args.message,
        ignore_patterns=[".git/*", ".pytest_cache/*", "__pycache__/*", "*.pyc", ".venv/*"],
    )

    print(f"Uploaded to https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
