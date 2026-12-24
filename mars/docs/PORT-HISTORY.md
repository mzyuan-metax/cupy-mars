# PORT-HISTORY —— 版本移植记录

> 表格化逐版本记录；「转支持记录」表承载 §5A 初判不支持→转支持机制。
> 双版本线：main = 上游 v14.3.0（主线）；branch `12.0` = 上游 v12.0.0（厂商对齐线）。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-22 | 勘察（无构建） | 3.10.2.6 | 上游构成勘察 + 真机栈勘察（libsymbol_cu 733 符号/libruntime_cu 756 w* 符号/数学库 hc* 原生）+ NVRTC 等价命门 spike 三轮（hcrtc/wnvrtc JIT→launch 数值 0 错；warp64 shuffle 双模式） | — | spike 全绿（JIT 主计算路径无阻断） | —（勘察记录） |
| 2026-12-23 | v14.3.0 | 3.10.2.6 | 26 文件最小侵入补丁（+346/-64；构建层适配路线，无符号盲替换）；构建 18 轮迭代 | — | numpy 对拍 21/21、JIT 9/9、API 采集 485 顶层（ufuncs 25/25、fft 18/18、linalg 21/24、random 19/19、sparse 11/14、ndimage 见 KNOWN-ISSUES KI-CUPY-02） | main / v14.3.0 |
| 2026-12-23 | v12.0.0 | 3.10.2.6 | 12.0 线 18 文件补丁（复用主线 ~80% + nvrtc 编译期 compat 头 + cub pure-Python stub）；构建 7 轮迭代（R12-1→R12-7，路线 A：py3.12 + Cython 0.29.37） | — | numpy 对拍 21/21、JIT 9/9（JIT-R3）、API 采集 454 顶层（ndimage 5/16——jitify 路径缺口 KI-CUPY-03） | 12.0 / v12.0.0 |
| 2026-12-25 | 功能测试闭环（双线复核） | 3.10.2.6 | 无源码改动（测试与文档：mars/tests runner + SoftLink 后端冒烟 + 补丁面回归 + mars/ 目录 + README 双版） | 性能基线建立（PERF.md：SDK 同口径 hcBLAS/hcFFT 基线 + CuPy 绝对值） | 复核见 `../reports/`（runner 实跑数据）；新发现：KI-CUPY-01（fp32 GEMM TF32 级精度）/KI-CUPY-02（ndimage JIT 冲突）/B-9（sys.path 遮蔽） | main + 12.0（增量提交） |

## 转支持记录（§5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无——当前无「初判不支持→转支持」条目；KI-CUPY-02/KI-CUPY-05 为待深挖候选） | — | — | — | — | — | — |

## 反哺去向（§0.10 三类）

| 类别 | 目标 | 内容摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-cupy` | 功能测试闭环口径（runner 五步/双线复核/新发现三则）；12.0 线构建验证完成状态回填 | 2026-12-25 |
| ② 平台技能 | `mars-hpcc-offline-build` 等 | SoftLink 四后端运行形态（含 12.0 编译期绑定差异）；fp32 GEMM TF32 级精度对拍口径；验证脚本 sys.path[0] 遮蔽陷阱 | 2026-12-25 |
| ③ 项目规范 | `mars-hpcc-github` | （本轮无规范级新发现；runner 遮蔽陷阱若跨项目复现 ≥2 则晋升） | — |

> 技能稿：`cupy-mars-work/skill-update-SKILL.md`（双写由 lead 执行：
> 资产库 `mars-hpcc-agents/skills/` → `~/.dsh/skills/`）。