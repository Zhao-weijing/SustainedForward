#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
ARGS="$(tr '\n' ' ' < "$ROOT/configs/cifar10_pretrain_args.txt")"

cd "$ROOT"
PYTHONPATH="$ROOT/source:${PYTHONPATH:-}" python "$ROOT/source/pretrain_reconstruction.py" $ARGS

