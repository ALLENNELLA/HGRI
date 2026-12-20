# Data and reproduction guide / 数据与复核

[English results](../README.md) · [中文结果](../README.zh-CN.md)

## Run locally / 本地运行

From the repository root with Python 3.10+ / 在仓库根目录运行以下命令，仅需 Python 3.10 以上标准库。

```sh
python HGRI/verify.py
python HGRI/online_pilot/joint_rule.py
python HGRI/dashboard.py
python HGRI/figure.py
```

Open `index.html` for interventions or `diagnosis.html` for diagnostics from the repository root. Both work offline. Use `#zh` for the Chinese view. The verification script recomputes cumulative edits, pooled PER, module differences, rule outcomes and selected future scores. It reads saved picks. Training the selector again requires the original vectors and date gaps.

从仓库根目录离线打开 `index.html` 查看干预，打开 `diagnosis.html` 查看诊断。两页均可切换中英文。脚本从逐批错误数核对累计值与场景 PER，检查规则判定、模块差和前推推荐的后续错误。脚本读取已有推荐记录，重新训练选择器还需原始向量和日期间隔。

## Tables / 结果目录

All paths are under [results](results). Each directory preserves its own design. Keep model histories, seeds and splits separate. Use `day` to group repeated observations of a participant-day across models. IDs are chronological within participant across the release. Gaps in numbering do not represent elapsed days.

同一被试的日期按公开表中出现的先后次序统一编号。不同模型出现相同 `day` 时需要分组，编号差不能用来推算间隔天数。各目录的试验设计不同，保留场景、被试、日期、划分、种子、策略和对照分别分析。

|Directory|What it contains / 内容|
|---|---|
|[joint_s42_01](results/joint_s42_01)|780 trajectories, 18,420 scored windows, 882 rule decisions. 逐日、逐批、回退与事后选择上限。|
|[diagnose_strategy_s42](results/diagnose_strategy_s42)|39 cases, 312 diagnostic rows, 1,248 matched contrasts, forward scores and sensitivity. 逐日解释、配对差、前推选择和阈值敏感性。|
|[day_random_s42](results/day_random_s42)|Disjoint within-day sampling and cross-day comparisons. 同日随机抽样、日期对和置换检验。|
|[stability_s42](results/stability_s42)|Ordered groups, convergence, ICC, lag and checkpoint comparisons. 有序分组、收敛性、组内相关系数与检查点。|
|[window_s42](results/window_s42)|Future shift estimation by observation window. 不同观测窗口的逐日估计。|
|[phase2_s42](results/phase2_s42)|Earlier seven-strategy continuous pilot. 较早的七策略连续校准。|
|[paired_s42](results/paired_s42)|506 decisions and 3,036 branches from matched states. 同起点配对干预。|
|[factor_s42](results/factor_s42)|4,758 branches varying starting state, data use and step budget. 起点、数据、步数消融。|
|[extension](results/extension) · [candidates](results/candidates)|Offline results for 68 model-day combinations, with train, validation and test splits and seeds 42–44. 早期离线实验保留每种子和划分记录，训练集表现不能作为独立证据。|

### Reading the columns / 字段说明

- `daily.csv` and `windows.csv` in the joint experiment use `scenario, day, seed, method`. The window spans sentences `after + 1` through `end` inclusive. `per` is a percentage and may exceed 100 when there are many insertions. The cumulative rate uses the sum of reference token counts. A positive `fewer_vs_B2` means fewer errors. `steps` counts optimization steps. Times ending in `_s` are seconds.
- 连续实验中 `after` 表示已经完成的句数，`end` 为本轮最后一句。`tokens` 是参考音素数。`per` 以百分数表示，插入很多时可超过 100%。累计率按总音素数计算。`fewer_vs_B2` 为正表示比三步 B2 少错。`steps` 记录优化步数，`_s` 表示秒。
- In `cases.csv`, `drop_T2` equals errors without T2 minus errors with T2, holding the other components of the full combination fixed. The same convention applies to A5, S3 and B2. `rank18` counts strictly better options plus one. `daily_pick` uses full-day diagnostics. `RULE` in the joint experiment is a separate cyclic policy.
- `drop_T2` 等于移除 T2 的轨迹错误数减去全组合错误数。正值说明加入 T2 有收益。`rank18` 为严格更优的候选数加一。`daily_pick` 依赖全天诊断，与循环切换策略 `RULE` 分开解释。
- In `forward.csv` use `observed=10`, `pool=fixed3`, and compare `selector=meta` with `direction`. `budget` adds six-step B2. `score_start` is the first scored sentence. Oracle rows use outcomes unavailable at decision time.
- 在 `forward.csv` 中用 `observed=10` 和 `pool=fixed3` 比较 `meta` 与 `direction`。`budget` 额外允许六步 B2。`score_start` 为首次计分的句子序号。事后最优使用决策时不可见的信息。

## Source boundary / 代码范围

[Model adapters](models) expose decoder operations. [Toolbox](toolbox), [registry](registry), [executor](executor) and [evaluation](evaluation) implement interventions, validation and execution. See [joint_online.py](online_pilot/joint_online.py) for the training loop, [joint_rule.py](online_pilot/joint_rule.py) for deterministic switching and [diagnose_strategy.py](online_pilot/diagnose_strategy.py) for the retrospective and forward analyses. No language model made these decisions.

[模型接口](models)配合[工具库](toolbox)、[注册表](registry)、[执行器](executor)和[评价模块](evaluation)。连续校准、规则脚本、诊断前推分析见上方源码链接。本次实验没有使用大模型决策。

The experiment scripts document the original research pipeline. They require external `cross_subject` and `src.model_a` code, pretrained models, recordings, private archives and scientific dependencies including PyTorch, NumPy, SciPy, h5py, PyYAML and RapidFuzz. Set `HGRI_PROJECT_ROOT` for the external project. Legacy study-specific day lists and audit paths were moved to `HGRI_PILOT_GROUPS`, `HGRI_EXTRA_VALIDATION_DAY`, `HGRI_PILOT_TRIALS`, `HGRI_AUDIT_DAY` and `HGRI_OFFLINE_TABLE`. The archived scripts expect the original layout. Use the commands above to check this public export.

原实验脚本依赖外部模型、数据加载器、受控数据和中间文件。涉及具体日期和路径的设置已改为环境变量。公开结果删除了采集日期、精确日间隔、路径和检查点标识，未包含原始神经信号、逐句标签、逐句预测、模型权重和高维向量。公开复核范围为表格级一致性和图表重建，未在公开环境复跑训练。
