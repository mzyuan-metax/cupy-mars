# KNOWN-ISSUES —— 已知问题与规避

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见 `../reports/api-coverage.md` 与 COVERAGE.md §3）分开记录。
> 初判不支持（⏳ 待深挖）条目同步登记于覆盖清单「初判不支持」节。

## 功能/精度类

### KI-CUPY-01 fp32 GEMM 为 TF32 级精度（平台库行为）

- **现象**：`cupy.matmul` fp32 与 numpy fp32 对拍存在 ~1e-4（64³）至 ~6.6e-3（512³）
  相对偏差；fp64 对拍 rtol=1e-10 全绿（2026-12-25 真机实测）。
- **根因**：hcBLAS fp32 GEMM 路径为 TF32 级精度（10 位尾数舍入），非移植缺陷——
  cu-bridge 将 cublasSgemm 映射至 hcblasSgemm，精度特性随 SDK 库。
- **规避**：高精度需求用 fp64 matmul（对拍口径与上游 validate 脚本一致）；
  fp32 大数组 matmul 结果按 ~1e-3 相对误差预期。
- **影响版本**：双线（main v14.3.0 / 12.0 v12.0.0，同 SDK 库路径）。
- **上游缺陷**：否（平台库行为）。
- **状态**：已定性（2026-12-25）；功能冒烟采用 fp64 严格 + fp32 宽容差双口径
  （mars/tests/test_backends_smoke.py B6）。

### KI-CUPY-02 陈旧 coverage_api.json 误导（ndimage 5/16 假象）——已解决

- **现象**：仓内旧 `coverage_api.json`（2026-12-23 提交）记录 ndimage 5/16，含 8 项
  filter kernel CompileException（`cuda_workaround.h: using cuda::std::add_const ...
  conflicts with declaration already in scope`）；与 COVERAGE.md「13/16 JIT 全绿」
  矛盾，一度判为功能缺口。
- **根因**：旧 JSON 为 R18 修复前陈旧数据（或当时 JIT 头定位环境差异）；2026-12-25
  runner S4 实跑复核 **13/16 复现 COVERAGE.md 口径**，8 项 CompileException 均不复现
  （filter kernel JIT 编译全绿）。旧 JSON 已以新数据刷新（reports/coverage_api.json）。
- **规避/教训**：覆盖率数据以 runner 实跑为准；提交前核对 JSON 与文档口径一致
  （本条即核对发现）。`cuda_workaround.h` namespace-std using 冲突若未来复现，
  调研方向：CUPY_USE_HPCC 下跳过 using 块。
- **影响版本**：无（数据卫生问题，非功能缺口）。
- **上游缺陷**：否。
- **状态**：已解决（2026-12-25 数据刷新 + 复核）。

### KI-CUPY-03 12.0 线 ndimage filter 走 jitify 路径 → JitifyException

- **现象**：12.0 线 ndimage filter 族全部 JitifyException: Runtime compilation failed。
- **根因**：12.0 的 ndimage filter 经 jitify 预处理路径；hcrtc `--pre-include` CUDA
  命名头缺口（jitify 模式已知限制，COVERAGE.md §3-7）。主线 14.3 ndimage 不走
  jitify（缺口形态不同，见 KI-CUPY-02）。
- **规避**：同 KI-CUPY-02（CPU scipy 过渡）；非 filter 函数可用。
- **影响版本**：12.0 v12.0.0。
- **上游缺陷**：否。
- **状态**：已定性（jitify 缺口的 12.0 特有表现）；⏳ 若 jitify compat 头机制落地
  可同步转支持。

### KI-CUPY-04 hpcc 浮点排序 NaN 排尾不保证

- **现象**：sort/argsort/lexsort 含 NaN 输入时 NaN 位置不保证排尾（无 NaN 输入语义
  与上游一致）。
- **根因**：SDK legacy cub 无 CCCL 3.5 NaN-last digit extractor（BaseDigitExtractor
  单参数模板）；cupy_thrust.cu hpcc 分支守护跳过该段。
- **规避**：排序前将 NaN 置最大键或排序后处理。
- **影响版本**：双线。
- **上游缺陷**：否。
- **状态**：已规避（功能可用，仅 NaN 语义边界）。

### KI-CUPY-05 bfloat16 未验证（ml_dtypes 未装）

- **现象/根因**：14.3 的 bfloat16 dtype 经可选依赖 ml_dtypes 暴露；离线环境未安装，
  未验证（C++ 头 cupy/bfloat16.cuh 在树内）。
- **规避**：需要 bf16 时装 ml_dtypes 后自验；fp16 全谱已对拍通过。
- **影响版本**：main v14.3.0。
- **状态**：⏳ 初判不支持（待深挖——装 ml_dtypes 即可验证，属环境补齐非能力缺口）。

### KI-CUPY-06 12.0 线 COO→CSR 重复项构造触发 hcspCoo2CsrKernel ATU trap

- **现象**：12.0 线 `cupyx.scipy.sparse.csr_matrix((data, (rows, cols)))` 输入含
  **重复 (row, col) 项**时，SDK `hcspCoo2CsrKernel<uint>` 触发 Xnack ATU fault
  （trapType 0x8，"kernel causes atu address translation error"）→ 进程上下文失效，
  后续 CUDA 调用级联 cudaErrorIllegalAddress。
- **隔离取证（2026-12-25，8192² nnz=2^20 同种子输入）**：
  - 12.0 random（含重复）：**trap**；12.0 sorted（含重复）：**trap**；
  - 12.0 nodup（去重后）：**OK**；main 线 random（同输入含重复）：**OK**
    （main nnz=1040440 与 12.0 nodup 一致——main 路径正确合并重复项）。
  - 根因定界：12.0 cupyx sparse 的 COO→CSR 路径（SDK legacy Coo2Csr API 调用序列）
    对重复项处理缺陷；main 线（14.3）路径不受影响。S2 对拍（21/21）未暴露——
    其对拍用结构化无重复 COO。
- **规避**：构造前去重/排序合并（`np.unique` on key，nodup 实证 OK）；或改用
  main 线（v14.3.0）。
- **影响版本**：12.0 v12.0.0（main 线无此问题）。
- **上游缺陷**：否（12.0 代际 cupyx 路径 + SDK legacy kernel 交互；14.3 路径已规避）。
- **状态**：已定界 + 已规避（2026-12-25）；❌ 能力缺口登记于
  `../reports/ops-coverage.md` §2-4 与 `../reports/api-coverage.md`；转支持候选 =
  14.3 式自研转换路径重放（工作量评估后定）。

## 构建/运行环境类（已规避，详见 AGENTS.md §5）

| # | 现象 | 根因 | 规避 | 状态 |
|---|---|---|---|---|
| B-1 | 宿主 g++ UINT_MAX 未定义 | SDK thrust/limits.h 劫持 `<limits.h>` | CUPY_INCLUDE_PATH 白名单排除 thrust/hctlass 等 + `-include climits` | 已规避 |
| B-2 | 探测/扩展链接失败 | bridge cuda.h 链引用 `__wcuda_version_internal__` | build_and_run hpcc 自动注入 runtime_cu | 已规避 |
| B-3 | nccl.h 新 API 符号缺失 | cu-bridge nccl 面超 SDK libhccl | nccl 特性 hpcc 排除（优雅降级） | 已规避 |
| B-4 | cub 派发头 htcc 编译错 | dispatch_reduce.cuh HCstream_st 不完整类型 | cub 特性排除（通用归约回退） | 已规避 |
| B-5 | cusparse 符号 AttributeError | legacy API 块门控 `CUPY_CUDA_VERSION==0` | 门控扩展 `or CUPY_USE_HPCC`（pyx+pxd 同改） | 已规避 |
| B-6 | denseToSparse INVALID_VALUE | hcsparse 要求 analysis/convert 同描述符 | convert 前重跑 analysis（cupyx/cusparse.py） | 已规避 |
| B-7 | 12.0 `import distutils` 失败 | py3.12 无 stdlib distutils | setuptools _distutils_hack shim（venv 必装 setuptools） | 已规避 |
| B-8 | 12.0 bundled fp16 头编译错 | cuda_fp16.hpp 72 处 'h'/'l' asm 约束 htcc 拒 | core.pyx 跳过 bundled 目录，用 bridge include 0-asm 头 | 已规避 |
| B-9 | 验证脚本循环导入 ImportError | 仓库根 cupy/ 源码目录遮蔽已装 wheel（sys.path[0]） | 验证脚本拷出仓库根运行（runner 已内置） | 已规避（2026-12-25 新发现） |

## 反哺去向（§0.10）

| 经验 | 类别 | 目标技能 | 日期 |
|---|---|---|---|
| SoftLink hpcc 分支四后端口径（nvrtc→wnvrtc@libruntime_cu、driver/runtime→libsymbol_cu、cufft→libhcfft、cusparse→libhcsparse）+ 12.0 编译期绑定差异 | ② 平台 | mars-hpcc-offline-build（cu-bridge 运行时形态条目） | 2026-12-25 |
| fp32 GEMM TF32 级精度（对拍须 fp64 严格口径） | ② 平台 | mars-hpcc-gpu-specs（精度口径）候选 | 2026-12-25 |
| 验证脚本 sys.path[0] 遮蔽已装 wheel（仓库根运行陷阱） | ② 平台 | mars-hpcc-offline-build（运行环境坑） | 2026-12-25 |
| 12.0 COO→CSR 重复项 hcspCoo2CsrKernel ATU trap（隔离取证法：random/sorted/nodup 三态对照） | ② 平台候选 | hcsparse legacy 路径重复项缺陷——跨项目 hcsparse 使用者注意 | 2026-12-25 |
| 覆盖率 JSON 陈旧数据误导（以 runner 实跑为准） | ③ 规范候选 | mars-hpcc-github（报告数据卫生）——待跨项目复现晋升 | 2026-12-25 |
| 项目迭代全史 | ① 项目 | mars-hpcc-cupy（skill-update-SKILL.md） | 2026-12-25 |