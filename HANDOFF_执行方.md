# 交接文档 · 执行方（写代码 / 跑实验）

> 本文档交给**负责写代码、跑实验、出结果**的 agent（执行方）。项目定位、决策、验收标准见另一份《交接文档 · 主控方》，执行方按本文档落地。
> 交接时间：2026-12-02 ｜ 仓库最新 commit：`4216384`（已 push origin/main）

---

## 0. 你在做什么（30 秒背景）

项目做**医学 LLM 交互式诊断的失效分析**：让 LLM 当医生，在对话里逐轮问诊、采病史/检查，最后下诊断。已定位到失效在**证据采集层**，并做了一个**零训练双组件插件**（8维证据框架 + CEV-GR 四检查门控），在 refine 底座 +10pp、roleplay 底座 +15pp。

**你当前唯一的核心任务（P0）**：把"关键检查"的度量标准从旧的 confirmatory（确诊）定义重标注为**判别性（discriminating）**定义，产出两个干净指标（方向命中率 + 判别检查覆盖率），并用反例检验证明度量没循环。任务细节见 §6。

---

## 1. 环境与仓库

```bash
# 仓库根目录（代码 + 数据 + 结果 + 文档全在这）
REPO=/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1d7e-faa84c687000/medical-llm-interactive-diagnosis
cd $REPO

# Python 3.11；依赖已装（openai/requests/pandas 等）
# 密钥：config/api_keys.env（不入库），需要 DASHSCOPE_API_KEY（qwen）与 DEEPSEEK_API_KEY（deepseek judge）
git remote -v   # origin = github.com/YongJieLai/medical-llm-interactive-diagnosis
```

目录结构速览：

```
src/                              # 全部实验脚本（跑批/判分/覆盖率/归因）
benchmarks/eid-benchmark/         # EID-Benchmark fork；场景在 src/eid/scenarios/，数据在 data/
benchmarks/{agentclinic,meddxagent,...}/   # 被移植方法的原始代码（一般不动）
results/coverage_analysis/        # 逐例判分 percase_<mode>.json + 覆盖率 + key_facts
docs/                             # 研究文档（core-narrative 主线 / experiments-ledger 总账）
DELIVERY.md                       # 旧交付快照（⚠️ 部分数字已过时，以 README/core-narrative 为准）
```

---

## 2. 判分口径（红线，出错会污染一切结论）

统一用 `deterministic_judge`（规则层 + DeepSeek 兜底），答案归一化后与 ground_truth 严格匹配。

**两个已知坑，务必遵守**：

1. **cot 判分必须提取 `DIAGNOSIS:` 后的最终诊断，不能喂全文**。
   - `analyze_coverage.py` 直接把 cot 的 `THOUGHT+DIAGNOSIS` 全文喂给 judge，规则层子串命中思考过程病名 → 得出 94.0%（掺水）。
   - 正确做法：像 `summarize_paper_modes.py` 里的 `extract_cot_diagnosis(pred)` 先提取 `DIAGNOSIS:` 后的文本再判 → 85.5%（171/200）。
   - 规则层见 `src/deterministic_judge.py`（`rule_judge` + `TRUTH_EQUIV` 同义词表 + `NEGATIVE` 互斥表）。

2. **判分缓存污染**：`results/coverage_analysis/verdicts.json` 缓存 key 为 `mode::cid`，若重跑同一 mode 的判分但改了跑批产物，旧 verdict 不会失效。重判前先清缓存（或确认 key 区分了新旧 run）。

---

## 3. 关键命令

### 3.1 跑批（跑一个场景，产出 trace）

```bash
cd $REPO
# 单模式跑 200 例 / 16 轮 / 10 workers
python3 src/run_paper_modes.py <mode> 200 16 10

# 6 分片并行（大批量用这个）
for i in 0 1 2 3 4 5; do
  SHARD_ID=$i SHARD_TOTAL=6 python3 src/run_paper_modes.py <mode> 200 16 6 &
done; wait
```

- `<mode>` 支持 36 个（cot/roleplay/react/sc/refine/refine_cv*/roleplay_cv*/sc_cover/medclarify/mediq/uot 等），完整列表见 `docs/experiments-ledger.md` 或 `src/run_paper_modes.py --help`。
- trace 落到 `benchmarks/eid-benchmark/results/medqa/<mode>/qwen-plus/16_turns/record/<case_id>.json`，`run_one` 对已存在非空文件 SKIP（断点续跑）。

### 3.2 判分 + 覆盖率

```bash
# 逐例判分 + 覆盖率，产出 results/coverage_analysis/percase_<mode>.json
python3 src/analyze_coverage.py <mode>
python3 src/analyze_coverage.py --all        # 全部 12+ 模式
python3 src/analyze_coverage.py --report     # 只读缓存出报告
```

### 3.3 汇总判分（论文 5 模式，含 cot 正确口径）

```bash
python3 src/summarize_paper_modes.py         # 产出 results/paper_modes_judge_summary*.json
```

### 3.4 oracle 上界实验

```bash
python3 src/run_oracle_ceiling.py            # oracle_full / oracle_exam / oracle_key 三档
```

---

## 4. 数据文件

| 文件 | 内容 | 用途 |
|---|---|---|
| `benchmarks/eid-benchmark/data/agentclinic_medqa_segmented.jsonl` | 200 例原始数据（`id`, `atomic_facts{patient_facts, exam_facts}`, `ground_truth`） | 主数据集 |
| `benchmarks/eid-benchmark/data/agentclinic_medqa_panel.jsonl` | 补全面板版（exam_facts 14.87→39.5 条/例） | 面板补全负结果实验 |
| `results/coverage_analysis/key_facts.json` | ⚠️ 旧 confirmatory 关键事实标注 | **已作废，勿引用** |
| `results/coverage_analysis/verdicts.json` | 判分缓存（`mode::cid` → correct） | 重判前注意清理 |
| `results/coverage_analysis/percase_<mode>.json` | 各模式逐例判分明细 | 所有准确率的来源 |

---

## 5. 当前已完成的实验（勿重复劳动）

主线实验**全部跑完**，percase 文件都在 `results/coverage_analysis/`。核心数字（200 例口径，均从 percase 读）：

| 方法 | 准确率 | 信息覆盖率 |
|---|---|---|
| cot（静态上界） | 85.5% | — |
| 方案A = refine_cv_cover | **65.0%** | 50.1% |
| roleplay_cover | 64.0% | 45.3% |
| refine_cover（8维无CEV-GR） | 60.0% | 48.5% |
| sc | 59.0% | 32.4% |
| refine_cv（仅CEV-GR） | 58.5% | 32.4% |
| refine（基线） | 55.0% | 33.2% |
| roleplay（基线） | 49.0% | 32.3% |

完整 36 方法总账见 `docs/experiments-ledger.md`。

---

## 6. 下一步任务（P0）：判别性关键检查重标注

### 6.1 背景（为什么做）

旧 `key_facts.json` 把"关键检查"标成"确诊该病的检查"（confirmatory），且开卷给答案，导致三个掺水点（标准错位 / 执行违背 / 循环依赖）。导致 oracle_key 80%、关键检查覆盖率 42.3%/61.1%/59.6% 等数字**全部作废**。

### 6.2 任务定义（完整方案见 `docs/discriminating-key-exam-definition.md`，务必先读）

按新定义重标 200 例，产出两个正交指标：

| 指标 | 定义 | 度量对象 |
|---|---|---|
| **方向命中率** | 正确诊断 D\* ∈ top-k 鉴别诊断的 case 占比 | 知识缺口（方向是否想到） |
| **判别性检查覆盖率** | 方向对的 case 里，采到的判别性检查 / 总判别性检查 | 检查选择质量 |

判别性检查定义（一句话）：给定「主诉+病史」确定的候选集 S（含 D\*），检查 e 是"判别性关键"当且仅当 **e 的结果在 D\* 与 S 中至少一个竞争诊断之间产生不同预期**。

### 6.3 标注流程（4 步）

1. **构造候选集 S**：仅用 `patient_facts`（不给 exam_facts），让 LLM 生成 top-k 鉴别诊断（k 待主控方拍板，暂按 5）。**不告诉它答案、不要求猜对**。
2. **判定方向命中**：D\* ∈ S → 情形1（方向对，进覆盖率分母）；D\* ∉ S → 情形2（方向错，单独计方向命中率，不进覆盖率分母）。
3. **标注判别性检查**：对 S 中两两配对 (D_i, D_j)，LLM 遍历 exam_facts，标出能在两者间产生不同预期的检查。**正确答案只在最后一步筛"含 D\* 的配对"，不参与判定**。
4. **可选强度分层**（主控方若拍板要 strong/weak 再做）。

### 6.4 反例检验（必做，任务的完成标准）

标注完必须验证"判别覆盖率"与"正确率"解耦，四格表：

| | 采到判别检查 | 未采到 |
|---|---|---|
| 诊断对 | A | B |
| 诊断错 | C | D |

- **B、C 格占比显著 > 0**（存在"没采却对"和"采了却错"的反例）→ 度量真实，完成。
- A+D ≈ 100% → 又循环了，返工。

### 6.5 交付物（给主控方验收）

1. 新的判别性标注数据（覆盖 200 例，建议存 `results/coverage_analysis/discrim_key_exams.json`）。
2. 方向命中率 + 判别检查覆盖率两个数字（方案A vs 基线的对比）。
3. 反例检验四格表。
4. 一句结论：**方案A 的 +10pp 是否因采到更多判别检查**（坐实 / 证伪）。

### 6.6 实现建议

- 现有 `src/analyze_key_facts.py` 是**旧 confirmatory 标注**，不要直接复用，参照其 `--annotate/--report` + ThreadPoolExecutor 的结构写新脚本 `src/annotate_discrim_key_exams.py`。
- 标注用 DeepSeek（`src/llm_client.py` 的 `get_llm` / `chat`，`json_mode=True`），200 例并行 + 断点续跑（存中间 json，已标注的 skip）。
- 候选集构造（步骤1）与配对标注（步骤3）可拆两个脚本/两阶段，便于单独调试。

---

## 7. 已知坑（前人踩过）

1. **tiktoken 沙箱 SSL 问题**：已用 `DummyTokenCounter` 绕过，不要动 `llm_client.py` 里的相关配置。
2. **xargs 传参失败**：跑批脚本传 case 参数时，`echo "case" | xargs python3` 会失败，用 `xargs -a file python3` 或直接循环。
3. **判分缓存污染**：见 §2 坑 2，重跑同 mode 前清 `verdicts.json`。
4. **旧脚本 hardcode 路径**：`src/evidence_annotate.py` 里 BASE 写死成 `/workspace/medical_llm_exp/...`，该脚本已废弃，勿用；新脚本一律用 `Path(__file__).resolve().parent.parent` 定位 REPO。
5. **内容审核 400**：qwen-plus 偶发对某些病例返回 inappropriate content 400（如 medqa_188/_59），跑批时单例 try/except 跳过并记录，不计入分母。
6. **percase 判分与 paper_modes 汇总的 cot 数字不同**：85.5%（summarize_paper_modes 提取 DIAGNOSIS 口径）vs 94%（analyze_coverage 喂全文口径）。**一律以 85.5% 为准**。

---

## 8. 红线（违反即返工）

1. **不得引用作废数字**：oracle_key 80%、关键检查覆盖率 42.3%/61.1%/59.6%、env_unavailable 61.9%，重标注完成前标"作废"。
2. **cot 判分必须提取最终 DIAGNOSIS**（§2 坑 1）。
3. **不泄题**：任何采集增强只能给类别级静态框架，不能注入病例专属检查清单。
4. **口径疑问升级**：数字口径、泄题边界拿不准时，升级主控方拍板，不自行决定。
