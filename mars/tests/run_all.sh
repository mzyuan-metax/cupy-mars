#!/usr/bin/env bash
# =============================================================================
# cupy-mars 功能测试一键 runner（真机 Mars GPU，air-gapped 环境）
#
# 用法（真机，仓库根目录或任意位置均可——路径自解析）：
#   bash mars/tests/run_all.sh
#
# 覆盖步骤（按序，任一 GPU 步骤失败即中止后续 GPU 步骤）：
#   S0 补丁面回归（静态，CPU）：26 文件（main 线）/ 18 文件（12.0 线）hpcc
#      补丁标记存在性核查（test_patch_regression.py）
#   S1 SoftLink 后端冒烟（GPU）：nvrtc→wnvrtc@libruntime_cu /
#      driver+runtime→libsymbol_cu / cufft→libhcfft / cusparse→libhcsparse
#      逐后端加载与数值冒烟（test_backends_smoke.py）
#   S2 numpy 对拍（GPU）：validate_numpy_parity.py（21 项核心门禁）
#   S3 JIT 内核（GPU）：validate_jit_kernel.py（9 项命门复验）
#   S4 API 面采集（GPU）：dump_api_surface.py → mars/reports/coverage_api*.json
#
# 环境（可被外部环境变量覆盖）：
#   CUPY_VENV          python venv（自动探测：14.3.x→venv-cupy / 12.0.x→venv-cupy12）
#   CUDA_VISIBLE_DEVICES  默认 1（GPU1；GPU0 为外部服务保留）
#   GPU_LOCK_FILE      flock 锁文件（存在才启用排队；默认 /home/test/.gpu-test.lock）
#   STEP_TIMEOUT       单步超时秒数（默认：S1/S2/S3=2400，S4=1800，S0=120）
#
# 运行条件：仅真机（需 Mars HTHPCC SDK /opt/hpcc + cu-bridge 包装目录
# ~/fa-cudir + 已装 cupy 的 venv）；本地沙箱无 GPU，S1–S4 不适用（S0 可跑）。
# =============================================================================
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"   # mars/tests → mars → 仓库根
REPORTS="$REPO/mars/reports"
mkdir -p "$REPORTS"

# ---- 版本线探测（cupy/_version.py）----------------------------------------
VER_FILE="$REPO/cupy/_version.py"
if [ ! -f "$VER_FILE" ]; then
  echo "ERROR: $VER_FILE not found — run from a cupy-mars worktree"; exit 2
fi
VER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "$VER_FILE" | head -1)"
case "$VER" in
  14.*) LINE=main ;;
  12.*) LINE=12.0 ;;
  *)    echo "ERROR: unrecognized cupy version '$VER'"; exit 2 ;;
esac
echo "== cupy-mars feature test runner =="
echo "repo:   $REPO"
echo "line:   $LINE (upstream v$VER)"

# ---- 环境与工具链 ----------------------------------------------------------
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_PATH="${CUDA_PATH:-$HOME/fa-cudir}"          # cu-bridge nvcc 包装目录
export CUPY_HPCC_INCLUDE_PATH="${CUPY_HPCC_INCLUDE_PATH:-$CUDA_PATH/include}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"  # GPU1（GPU0 外部服务勿动）

VENV="${CUPY_VENV:-}"
if [ -z "$VENV" ]; then
  case "$LINE" in
    main) VENV=/home/test/venv-cupy ;;
    12.0) VENV=/home/test/venv-cupy12 ;;
  esac
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "ERROR: venv python not found: $VENV (set CUPY_VENV)"; exit 2
fi
PY="$VENV/bin/python"
echo "venv:   $VENV"
echo "gpu:    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ---- GPU 排队锁（存在锁文件才启用；防假死由 timeout 兜底）------------------
LOCK_FILE="${GPU_LOCK_FILE:-/home/test/.gpu-test.lock}"
if [ -e "$LOCK_FILE" ]; then
  echo "gpu:    flock $LOCK_FILE (wait up to 7200s)"
  exec 9>"$LOCK_FILE"
  if ! flock -w 7200 9; then
    echo "ERROR: GPU lock timeout (7200s)"; exit 3
  fi
fi

T_SMOKE="${T_SMOKE:-2400}"; T_PARITY="${T_PARITY:-2400}"
T_JIT="${T_JIT:-2400}";     T_API="${T_API:-1800}"

declare -a STEP_NAMES STEP_RCS
FAIL=0

run_step() { # run_step <name> <timeout> <cmd...>
  local name="$1"; shift
  local tmo="$1"; shift
  echo ""
  echo "---- $name (timeout ${tmo}s) ----"
  timeout "$tmo" "$@"
  local rc=$?
  STEP_NAMES+=("$name"); STEP_RCS+=("$rc")
  if [ $rc -ne 0 ]; then FAIL=1; fi
  return $rc
}

# ---- S0 补丁面回归（静态，CPU-only；本地也可跑）----------------------------
run_step "S0 patch-regression" 120 \
  "$PY" "$HERE/test_patch_regression.py" --line "$LINE" --repo "$REPO" || {
    echo "FATAL: S0 failed — patch surface broken, aborting"; exit 1; }

# ---- S1 SoftLink 后端冒烟（GPU）--------------------------------------------
run_step "S1 backend-smoke" "$T_SMOKE" \
  "$PY" "$HERE/test_backends_smoke.py" --expect-version "$VER" || {
    echo "FATAL: S1 failed — runtime/backend broken, aborting"; \
    echo ""; printf '%s\n' "==== SUMMARY ===="; \
    for i in "${!STEP_NAMES[@]}"; do
      printf '%-28s rc=%d\n' "${STEP_NAMES[$i]}" "${STEP_RCS[$i]}"; done
    exit 1; }

# ---- S2 numpy 对拍（GPU，核心门禁 21 项）------------------------------------
# 注意：验证脚本必须拷出仓库根运行——脚本目录进 sys.path[0]，仓库根的
# cupy/ 源码目录会遮蔽已安装 wheel（循环导入 ImportError）。
SCRATCH="$REPORTS/_run"
mkdir -p "$SCRATCH"
cp "$REPO/validate_numpy_parity.py" "$REPO/validate_jit_kernel.py" \
   "$REPO/dump_api_surface.py" "$SCRATCH/"
run_step "S2 numpy-parity" "$T_PARITY" \
  env -C "$SCRATCH" "$PY" "$SCRATCH/validate_numpy_parity.py"

# ---- S3 JIT 内核（GPU，命门 9 项）--------------------------------------------
run_step "S3 jit-kernel" "$T_JIT" \
  env -C "$SCRATCH" "$PY" "$SCRATCH/validate_jit_kernel.py"

# ---- S4 API 面采集（GPU；输出落 mars/reports/，按线命名）--------------------
(
  cd "$REPORTS" && \
  timeout "$T_API" "$PY" "$SCRATCH/dump_api_surface.py" \
    > "$REPORTS/api-surface-$LINE.log" 2>&1
  rc=$?
  if [ -f "$REPORTS/coverage_api.json" ]; then
    if [ "$LINE" = "12.0" ]; then
      mv -f "$REPORTS/coverage_api.json" "$REPORTS/coverage_api_12.json"
    fi
  fi
  exit $rc
)
rc=$?
STEP_NAMES+=("S4 api-surface"); STEP_RCS+=("$rc")
[ $rc -ne 0 ] && FAIL=1

# ---- SUMMARY ----------------------------------------------------------------
echo ""
echo "==== SUMMARY (line=$LINE v$VER) ===="
for i in "${!STEP_NAMES[@]}"; do
  printf '%-28s rc=%d\n' "${STEP_NAMES[$i]}" "${STEP_RCS[$i]}"
done
if [ $FAIL -eq 0 ]; then
  echo "ALL STEPS PASS"
  exit 0
else
  echo "SOME STEPS FAILED"
  exit 1
fi
