#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


FORBIDDEN_SUFFIXES = {
    ".pt",
    ".pth",
    ".zip",
    ".npz",
    ".npy",
    ".h5",
    ".h5ad",
    ".pickle",
    ".pkl",
    ".pyc",
}
FORBIDDEN_NAMES = {
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
}
UNEXPECTED_PATH_PARTS = {
    "__pycache__",
    ".pytest_cache",
    "runs",
}
UNEXPECTED_PATH_PREFIXES = {
    "artifacts/checkpoints",
}
FORBIDDEN_TEXT_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![>}$A-Za-z0-9_.-])/data/[A-Za-z0-9_.-]+"),
]
ALLOWED_TEXT_SNIPPETS = {
    "/home/<user>",
    "/data/<user>",
}


def load_manifest(root: Path) -> dict:
    manifest_path = root / "RELEASE_MANIFEST.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check SF release package hygiene.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_ok = False
    manifest = {}
    try:
        manifest = load_manifest(root)
        manifest_ok = True
    except json.JSONDecodeError:
        manifest_ok = False

    required_files = manifest.get("required_files", [])
    missing = [path for path in required_files if not (root / path).exists()]

    forbidden = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and (path.suffix in FORBIDDEN_SUFFIXES or path.name in FORBIDDEN_NAMES)
    ]

    unexpected_paths = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if any(part in UNEXPECTED_PATH_PARTS for part in path.parts)
        or any(path.relative_to(root).as_posix().startswith(prefix) for prefix in UNEXPECTED_PATH_PREFIXES)
    ]

    text_leaks = []
    for path in root.rglob("*"):
        rel_path = path.relative_to(root).as_posix()
        if rel_path == "scripts/check_release_ready.py":
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        sanitized_text = text
        for snippet in ALLOWED_TEXT_SNIPPETS:
            sanitized_text = sanitized_text.replace(snippet, "")
        for pattern in FORBIDDEN_TEXT_PATTERNS:
            if pattern.search(sanitized_text):
                text_leaks.append({"path": rel_path, "pattern": pattern.pattern})
                break

    report = {
        "root": str(root),
        "missing_required_files": missing,
        "forbidden_files": forbidden,
        "unexpected_paths": unexpected_paths,
        "text_leaks": text_leaks,
        "manifest_json_valid": manifest_ok,
        "n_files": sum(1 for path in root.rglob("*") if path.is_file()),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if missing or forbidden or unexpected_paths or text_leaks or not manifest_ok else 0


if __name__ == "__main__":
    raise SystemExit(main())

