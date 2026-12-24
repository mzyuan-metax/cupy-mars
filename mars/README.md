# mars/ —— cupy-mars 移植工作目录

本目录承载 cupy-mars 移植项目的全部**新增**项目文件（上游源码树保持原始结构不动）。

## 子目录职责

| 路径 | 职责 |
|---|---|
| `QUICK_START.md` | 详细编译 / 验证 / 运行步骤（根目录 README 三节只留代码块） |
| `ENV.md` | 真机环境快照（SDK/驱动/工具链/venv/环境变量口径） |
| `PERF.md` | 性能基准与优化台账（SDK 同口径基线 + 绝对值 + 优化记录） |
| `PROMPT.md` | 完整移植/测试提示词（README「提示词」节的完整版） |
| `requirements.txt` | 本项目新增依赖的精确版本锁定（上游依赖清单保留原位） |
| `README.orig.md` | 上游 README 备份（移植前原始文件，防覆盖丢失） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 测试报告与覆盖率清单（ops-coverage / api-coverage，四态） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `tests/` | 功能测试代码（`run_all.sh` 一键 runner，可复现门禁） |
| `scripts/` | 依赖安装等脚本（install_deps.sh，离线感知） |

## 与根目录文档的分工

- 根目录 `README.md` / `README_CN.md`：仓库门面（十节规范），只放重要内容与可复制命令。
- 根目录 `AGENTS.md`：约束、条件、过程描述、验证数据、已知限制、审计记录。
- 根目录 `COVERAGE.md`：覆盖率主文档（构建特性矩阵 + API 覆盖 + 不支持清单）。
- 本目录 `reports/`：四态覆盖率清单（支持/不支持/初判不支持/转支持，按模块族）。
- 本目录 `tests/`：可复现测试代码（AGENTS §6 宣称的结论必须能被 runner 复现）。

## 维护技能

本目录结构与内容规范由以下本地技能维护（技能不随仓推送）：
`mars-hpcc-github`（目录/文档/测试报告规范）、`mars-hpcc-offline-build`（离线真机构建
验证）、`mars-hpcc-cupy`（本项目专属）、`mars-hpcc-audit`（审计门禁）。