# TSP 验证、优化器评估与消融

本目录提供旅行商问题（traveling salesman problem，TSP）的框架实现、生成优化器评估和消融材料。认知状态引导的框架搜索与搜索后固定优化器的评估分别执行。

## 材料与协议

- [system_code/](system_code/) 与 [initial_algorithm_library/](initial_algorithm_library/)：TSP 搜索实现及初始算法库。
- [generated_algorithm_10run/](generated_algorithm_10run/README.md)：七个固定生成优化器的 TSPLIB 评估。
- [baseline_reproduction_39dataset_10run/](baseline_reproduction_39dataset_10run/README.md)：ACOAV、HSDACO、IDCSA+3-Opt 的复现与统一表格。
- [figures/figure5.tex](figures/figure5.tex)：tsp225 消融图源与六组曲线数据。
- [三框架比较](../three_framework_comparison/README.md)：ch150 搜索比较、图 4 及论文中的生成案例。

TSPLIB 评估覆盖 39 个实例，种子为 20261001 至 20261010，每次要求完成 1,000 次优化器外迭代。对每个实例，从完成十次有效运行的生成优化器中选择平均巡回长度最短者，并报告同一组运行的样本标准差。已知最优均值触发的跳过只影响其他优化器尚未开始的运行；已开始的运行继续完成。完整有效性条件与跳过记录见生成优化器评估协议。

tsp225 消融含六种配置，每种五次独立搜索，记录第 0 至 15 代。初始化时各成员评估一次，新候选筛选三次，算法库容量为 20。实现见 [system_code/run_ablation_experiment.py](system_code/run_ablation_experiment.py) 和 [system_code/config/tsp_config.py](system_code/config/tsp_config.py)。图 5 的已有逐代汇总与五次运行依据位于 data/raw/tsp/evidence/tsp225_ablation_historical/。

## 使用

从发布根目录执行单次演示：

~~~bash
python -B tsp/generated_algorithm_10run/run_experiment.py --demo --algorithm algorithm_06 --seed 20261001
~~~

该命令使用随代码提供的 ch150 实例运行一个固定优化器，并输出试验记录。输入和结果校验方式见对应子目录说明。

框架搜索入口为 python -B tsp/system_code/main.py，消融入口为 python -B tsp/system_code/run_ablation_experiment.py。搜索需要配置 CSM_EVOLVE_API_KEY、CSM_EVOLVE_LLM_BASE_URL、CSM_EVOLVE_PHASE0_MODEL、CSM_EVOLVE_PHASE1_MODEL、CSM_EVOLVE_PHASE2_MODEL、CSM_EVOLVE_PROFILE_MODEL。

独立 TSP 搜索默认配置与 ch150 比较入口不同：前者由 system_code/config/tsp_config.py 定义，后者由 three_framework_comparison/ 中的适配入口定义。不要将一处的模型参数或筛选次数套用到另一处。

完整实例由 TSPLIB_DATA_ROOT 指定，默认位于发布根目录 data/raw/tsplib/。新搜索和消融分别写入 outputs/tsp/search/ 与 outputs/tsp/ablation/；每次搜索使用初始算法库的独立工作副本。运行前将临时目录及 Matplotlib、Numba 缓存设到项目内的可写位置。各入口依赖见相应 requirements.txt。

## 算法库更新

TSP 搜索按筛选得到的最短巡回长度比较优化器，数值越小越好。Crossover 必须优于当前最差成员；Mutation 有空位时接纳有效候选，满库时要求优于当前最差成员；Greedy 必须严格优于当前最优成员并替换它。替换后保留被替换成员的描述和评价信息。

判断与更新分别见 [framwork/csm_evolve.py](system_code/framwork/csm_evolve.py) 的 _check_library_save_condition() 和 [algorithm_library/manager.py](system_code/algorithm_library/manager.py) 的三个 process_* 方法。该筛选指标与 TSPLIB 搜索后按十次均值选择固定优化器的规则分开使用。
