# 生成 TSP 优化器的固定种子评估

本目录评估七个已生成的固定优化器。算法保存在 algorithms/，39 个实例及评估设置列于 [experiment_protocol.json](experiment_protocol.json)，已知最优巡回长度列于 [optimal_tour_lengths.json](optimal_tour_lengths.json)。本步骤不调用语言模型。

## 评估与选择

[run_experiment.py](run_experiment.py) 使用种子 20261001 至 20261010，独立校验返回巡回路线，并要求每次完成 1,000 次外迭代。距离为 TSPLIB EUC_2D 四舍五入整数距离，巡回长度包含返回起点的边。合法结果须满足状态、迭代数、源码和实例校验值等条件。

每实例选择具有完整十次有效运行且算术平均巡回长度最小的优化器，报告同一组运行的样本标准差。七个优化器是框架的候选输出，不作为七种外部比较方法。若某优化器十次有效运行的整数长度之和恰等于已知最优值的十倍，其他优化器在该实例上尚未开始的运行跳过；正在运行的试验完成后保留。部分运行不作为完整十次结果参与选择。

批量执行为每个优化器配置一个工作进程，按实例规模依次运行固定种子。合法性、跳过与选择分别由 read_existing_successes()、build_optimal_skip_state() 和 summarize_results() 实现。接口适配、外迭代计数和评分加速细节保留在 experiment_protocol.json 中。

## 输入、归档与新输出

完整实例默认位于发布根目录 data/raw/tsplib/，也可用 TSPLIB_DATA_ROOT 指定。已有逐运行记录位于 data/raw/tsp/generated_algorithm_10run/results/；新结果和复算汇总位于 outputs/tsp/generated_algorithm_10run/。跳过记录与完成记录分别保存。

从发布根目录执行：

~~~bash
python -B tsp/generated_algorithm_10run/run_experiment.py --demo --plan
python -B tsp/generated_algorithm_10run/run_experiment.py --summarize-only
~~~

第一条检查演示输入和算法，不运行求解器。第二条读取归档与输出目录中已有的有效记录，重建 summary.csv 和 selected_by_dataset.csv，不调用求解器。去掉 --summarize-only 将启动批量评估并跳过已有有效结果。

单次试验同时指定 --algorithm、--seed 和一个 --datasets 实例；演示模式 --demo 使用 ch150。该模式输出单次记录，不等同于完整的十次均值比较。依赖见 requirements.txt。
