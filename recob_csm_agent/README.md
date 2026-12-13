# RECOB 科学与工程验证案例

本目录在 Reliable Benchmarking of Experimental Optimization in Chemistry and Materials Science（RECOB）的五项单目标任务上验证认知状态引导框架。任务响应由固定代理模型提供。框架搜索结束后选定固定优化器，再进行独立最终评估；搜索期间的候选筛选不使用正式试验起点。

## 实验过程与指标

[config/experiment.json](config/experiment.json) 指定固定基准版本、五项任务、30 代搜索、容量为 30 的算法库、三个筛选试验和 20 个最终试验。每试验包含十个初始观测及 100 次顺序评价，单次试验时间上限为 600 秒。

筛选取三个试验终点最优目标值的平均值，并按任务的优化方向比较。代码对最大化任务取该均值的相反数，对最小化任务保留该均值，统一以较小的筛选分数为优。Crossover 要求优于当前最差成员；Mutation 有空位时接纳有效候选，满库时要求优于当前最差成员；Greedy 严格改进当前最优成员后替换它。认知状态、生成次序和候选评价见 [runner.py](src/recob_csm_agent/runner.py)，准入与描述保存见 [library.py](src/recob_csm_agent/library.py)。

最终评估使用 20 组官方配对初始观测。主要指标 Anytime Score 按固定任务参考值和每组初始最好值计算，越高越好；Final Score 另行保存。配对比较采用双侧精确符号检验，排除容差内持平，并对五任务、十基线的全部 50 项比较联合进行 Holm 校正。任务报告另保留任务内校正值。指标实现见 [metrics.py](src/recob_csm_agent/metrics.py)，联合校正见 [suite.py](src/recob_csm_agent/suite.py)。

## 固定优化器与结果依据

generated_algorithms/<task_id>.py 保存五项任务用于最终评估的优化器。它们包括从搜索生成候选或初始算法库中选出的程序，选择依据与源码 SHA-256 保存在 data/raw/recob_csm_agent/evidence/tasks/<task_id>/formal_selection.json。

下表保留 20 次配对试验的 Anytime Score 均值 ± 样本标准差。每任务列出的基线是该任务平均 Anytime Score 最高的官方基线；p 值来自全部 50 项比较的联合 Holm 校正。报告 ID 对应该任务固定源码哈希的前 12 位，定位到 tasks/<task_id>/results/<报告 ID>/ 的 task_summary.csv、per_trial_metrics.csv 和 paired_tests.json。

| 任务 | CSM-Evolve 的 Anytime Score | 平均 Anytime Score 最高的基线及其得分 | 50 项比较经 Holm 校正后的结果 | 报告 ID |
|---|---:|---:|---|---|
| AgNP反应速率 | 88.794 ± 5.045 | BoFire LogEI 76.994 ± 17.949 | 显著领先，p=0.0487 | `f28140fa84c9` |
| OPV器件衰减 | 69.618 ± 16.255 | BoTorch LogEI 84.577 ± 10.220 | 数值落后，不显著，p=0.2069 | `cd0b918e1e9e` |
| 移动制氢 | 69.123 ± 15.529 | CMA-ES 54.069 ± 14.774 | 显著领先，p=0.00765 | `26bccc42b5b4` |
| N-苄基化杂质控制 | 97.314 ± 1.466 | HEBO 96.024 ± 1.462 | 数值领先，不显著，p=0.2304 | `028ac858cbc7` |
| P3HT/CNT电导率 | 91.535 ± 5.700 | BoTorch LogEI 57.977 ± 18.236 | 显著领先，p=0.0000954 | `5c0ad4ea6d33` |

完整记录位于发布根目录 data/raw/recob_csm_agent/evidence/tasks/，包括初始化、已完成各代、候选源码、筛选与最终试验轨迹、请求元数据和报告。upstream/ 保存固定版本的任务接口、评分配置、初始设计、五个代理模型及官方基线历史；准备阶段记录位于 evidence/preflight/readiness.json。完整材料不进入 Git，逐文件索引见 [../data/MANIFEST.json](../data/MANIFEST.json)。

## 使用与输出

依赖见 requirements.txt，项目依赖声明见 pyproject.toml。正式基准默认从发布根目录 data/raw/recob_csm_agent/upstream/ 读取，也可用 RECOB_DATA_ROOT 配置，见 [assets.py](src/recob_csm_agent/assets.py)。模型密钥使用 ALPHAEVOLVE_API_KEY。

在本目录执行：

~~~bash
python -B main.py --help
python -B main.py demo --seed 4180748587
~~~

demo 使用随代码提供的十个 AgNP 初始观测及 32 个可行候选输入，调用固定优化器返回一个建议；它不计算候选响应，不调用模型 API 或基准代理模型，也不产生性能比较。

prepare 校验并补取固定版本的基准材料；run、suite 等正式入口及恢复参数见帮助。新实验、准备报告和缓存写入发布根目录 outputs/recob_csm_agent/；相对 --run-dir 也以该目录为基准。补取的基准文件保存在配置的基准数据目录中。

## 上游来源

[RECOB](https://github.com/XieZikai/RECOB)，固定版本 4249ad9387341b10dda12340b6031be8c364ecda。官方基线使用该版本的原始轨迹。代码、数据、模型及第三方结果的许可状态见 [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) 与数据清单。
