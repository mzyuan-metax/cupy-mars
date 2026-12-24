#!/usr/bin/env bash
# install_deps.sh —— cupy-mars 依赖安装（离线感知）
#
# 真机（air-gapped）：从 wheelhouse 离线安装（--no-index --find-links）。
# 本地有网环境：退化为常规 pip（仅开发 convenience；发布验证一律真机离线口径）。
#
# 用法：
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh [venv-python]
# 默认 wheelhouse：./wheelhouse（仓内不存在时提示）。
set -eu

PY="${1:-python3}"
WHEELHOUSE="${WHEELHOUSE:-$(pwd)/wheelhouse}"

echo "== cupy-mars dependency install =="
echo "python:    $PY"
echo "wheelhouse: $WHEELHOUSE"

if [ ! -d "$WHEELHOUSE" ]; then
    echo "WARN: wheelhouse not found at $WHEELHOUSE — falling back to online pip"
    "$PY" -m pip install -r "$(dirname "$0")/../requirements.txt"
    exit 0
fi

# 离线安装：运行依赖 + 构建依赖（wheelhouse 内齐套时全装）
"$PY" -m pip install --no-index --find-links "$WHEELHOUSE" \
    numpy cuda-pathfinder Cython setuptools wheel packaging
echo "done (offline). 12.0 line additionally needs: fastrlock"