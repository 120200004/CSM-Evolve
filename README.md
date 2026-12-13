# CSM-Evolve

Reference implementation, experiment entry points, and the integrity manifest for the paper
*Cognitive State-Guided Evolution of Black-Box Optimizers With Large Language Models*.

CSM-Evolve guides the generation of complete optimizer programs through a task-specific
cognitive state built from algorithm descriptions, evaluation outcomes, and recent search
evidence. Three generation paths are supported: Crossover integrates the mechanisms of two
selected parents, Mutation performs parent-free structural innovation around a diagnosed
bottleneck, and Greedy directly refines the current best optimizer. Three libraries store the
executable optimizers, their descriptions and outcomes, and the descriptions of replaced
optimizers.

## Quick start for reviewers

Three commands need no model access and no experimental data:

```bash
# 1) verify the package (about 2 s)
python -B scripts/verify_release.py

# 2) install the dependencies of one module (example: TSP evaluation)
pip install -r tsp/generated_algorithm_10run/requirements.txt

# 3) list what that module can run
python -B tsp/generated_algorithm_10run/run_experiment.py --help
```

## Package contents

| Item | Amount |
|---|---|
| Archive size / expanded size | 4.8 MB / about 44 MB |
| Files | 733 |
| Modules | 9 constrained tasks, CEC2022, TSPLIB, BBOB, RECOB, three-framework comparison, TSP evaluation |
| Generated optimizers included as source | 7 (TSP) + the per-task final libraries |
| Integrity metadata | `provenance.json` (692 source hashes), `data/MANIFEST.json` (42,072 registered records) |
| Demonstration inputs | `data/demo/ch150.tsp`, `data/demo/agnp_trial_00.json` |

The 42,072 run-level records registered in the manifest (about 1.07 GB) are **not** part of
this package; see `UNPACK_DATA.txt`.

## Environment and dependencies

- **Python**: 3.12 was used. Individual modules declare `requires-python` between 3.10 and
  3.13.5, so create one environment per module you intend to run.
- **No GPU** is required, and **no model access** is required for verification or for
  evaluating stored optimizers.
- **Dependencies**: every runnable module ships a `requirements.txt`. The common set is
  `numpy`, `scipy`, `numba==0.61.2`, `requests`, `matplotlib`; one constrained task also needs
  `deap`; the RECOB module needs `autogluon` 1.5.0 and its pinned closure. Install only the
  module you need.

## Expected output

`python -B scripts/verify_release.py` prints, on success:

```
PASS: 9 task entries and 135 initial algorithm references.
PASS: 692 source hashes, 569 Python files, JSON syntax, demo and package exclusions.
```

and exits with status 0. Adding `--with-data` would additionally check the 42,072 run-level
records; because those archives are not part of this package, the script exits with a message
explaining that data/raw is absent instead of reporting a hash mismatch.

## Contact during review

Review is double-anonymous. Please route data or code requests through the editorial office;
author details appear on the title page after acceptance.

---

# 中文说明

本发布包提供论文 Cognitive State-Guided Evolution of Black-Box Optimizers With Large Language Models 的框架实现、实验入口和结果依据。

CSM-Evolve 的核心是认知状态引导：根据算法描述、评价结果和搜索证据形成任务相关的认知状态，用于指导 Crossover 的机制融合、Mutation 的结构创新和 Greedy 对当前最优优化器的直接改进。Crossover 与 Mutation 先形成策略，再生成程序；Greedy 直接修改程序。算法库保存可参与后续搜索的优化器，算法描述库保存其描述与评价信息，淘汰算法描述库保留被替换优化器的描述与评价信息。

下面的实验用于验证框架及其生成的优化器。框架搜索的代数、候选筛选预算和优化器的最终评估预算分别定义，具体设置以相应入口、配置和归档记录为依据。

## 实验与文件

- [九任务四框架比较](frameworks/README.md)：九项约束连续优化任务上的框架搜索。
- [TSP 三框架比较](three_framework_comparison/README.md)：旅行商问题（traveling salesman problem，TSP）的 ch150 实例上，CSM-Evolve、LLaMEA 与 ReEvo 的搜索比较，以及论文中的生成案例。
- [TSP 优化器评估与消融](tsp/README.md)：39 个 TSPLIB 实例、七个生成优化器、三种文献基线及 tsp225 消融。
- [CEC2022](cec2022/README.md)：2022 IEEE Congress on Evolutionary Computation 单目标基准的十维、12 函数案例及最终优化器评估。
- [BBOB 认知状态引导对比](bbob/README.md)：四个地形上的完整系统与消融对比，含搜索入口和图表复现脚本。
- [RECOB](recob_csm_agent/README.md)：五项科学与工程优化任务上的框架搜索及固定优化器评估。
- [数据说明](data/README.md)：演示输入、实验归档与数据清单。
- [provenance.json](provenance.json)：已登记代码文件的来源及发布副本的大小、SHA-256。
- [scripts/verify_release.py](scripts/verify_release.py)：发布文件、语法和归档数据检查入口。

补充表 S1、S2 的计算口径、30 代搜索预算、平均首次达到各自最终结果的代数、截至该代结束的累计用量及三次独立搜索的均值方法分别见[九任务协议](frameworks/experiment_protocol.md#calculation-of-supplementary-table-s1)与[ch150 协议](three_framework_comparison/EXPERIMENT_PROTOCOL.md#calculation-of-supplementary-table-s2)。表中的候选评估按提交的候选程序计数；每个候选虽接受三次筛选运行，仍只计为一次评估。这些活动统计与任务性能指标分别报告。

## 算法库更新

通用规则按各任务的评价指标比较候选。Crossover 要求优于当前最差成员；Mutation 在有空位时接纳有效候选，满库时要求优于当前最差成员。这两条路径接纳的候选在有空位时加入，满库时替换当前最差成员。Greedy 只在严格改进时替换当前最优成员，无论是否仍有空位。被替换成员的描述与评价信息保留在淘汰算法描述库中。

CEC2022 在这些路径规则上允许持平候选入库，同时保护当前最优成员。持平的定义、各路径的比较对象和容量处理见 [CEC2022 说明](cec2022/README.md#算法库更新)。该处理是任务实现中的准入设置；框架核心仍是认知状态对优化器生成的引导。

## 使用与检查

各模块的依赖声明、运行目录、模型环境变量和命令见对应说明。不同框架保留各自的依赖环境。

在发布根目录执行：

~~~bash
python -B scripts/verify_release.py
python -B scripts/verify_release.py --with-data
~~~

第一条检查代码文件、JSON、演示输入及已登记文件的校验值；第二条还读取本地完整归档，核对数据清单、搜索记录和图 4、图 5 的数据。两条命令均不调用模型，也不重新运行搜索。它们不替代完整实验复现。

## 数据与运行产物

演示输入随代码提供。完整实验输入和记录位于 data/raw/，由 .gitignore 排除，单独克隆代码不包含这些材料；随论文提供的压缩发布包将七个数据模块分别保存为内部 ZIP，解压方法见 data/README.md。逐文件索引见 [data/MANIFEST.json](data/MANIFEST.json)；当前 status 为 preparation，永久归档 DOI 尚未填写。

新结果使用各入口指定的输出目录。outputs/ 和各框架原生运行目录不提交 Git。已有归档、程序来源与第三方许可说明保留在各模块及清单中。

补充表 S1、S2 的21次搜索原始记录位于 data/raw/search_activity/native/，按框架、任务和运行编号保存。执行 python -B scripts/recompute_search_activity.py 可直接复算两表 token 均值和认知诊断、策略设计的合计占比。
