# TSP 文献基线复现与统一结果表

本目录提供 ACOAV、HSDACO 和 IDCSA+3-Opt 的实现与评估入口。协议见 [experiment_protocol.json](experiment_protocol.json)。每种方法在 39 个 TSPLIB 实例上使用种子 20261001 至 20261010，每次完成 1,000 次外迭代。返回路线须为合法巡回，独立重算的闭环长度须与记录一致。

## 已有结果核对

已有逐运行记录位于发布根目录 data/raw/tsp/baseline_reproduction_39dataset_10run/results/。各方法原记录和 independent_* 工作记录共同支撑 unified_baseline_runs.jsonl 的 1,170 个有效方法—实例—种子组合，以及 unified_baseline_table.csv 的均值与样本标准差。

从发布根目录执行：

~~~bash
python -B tsp/baseline_reproduction_39dataset_10run/build_unified_table.py --check
~~~

[build_unified_table.py](build_unified_table.py) 校验实例、源码版本、迭代数和巡回长度，再按方法、实例、种子去重并重算结果。CSM-Evolve 列从七个生成优化器的完整十次记录中按最低均值选取。--check 与归档表和统一逐运行文件比较，不写文件；不带该选项时将复算文件写入 outputs/tsp/baseline_reproduction_39dataset_10run/。该脚本读取归档源记录；新试验不会自动替换归档。

## 运行新试验

[run_independent_worker.py](run_independent_worker.py) 为指定方法分配四个分片之一，支持固定种子筛选及 --job-list。查看一个分片在指定种子下的待运行任务：

~~~bash
python -B tsp/baseline_reproduction_39dataset_10run/run_independent_worker.py --algorithm idcsa3opt --shard 0 --seed 20261001 --plan
~~~

去掉 --plan 执行分配的试验。默认输出位于 outputs/tsp/baseline_reproduction_39dataset_10run/independent_<algorithm>_<shard>/，可用 --output-dir 指定。输入默认从 data/raw/tsplib/ 读取，也可用 TSPLIB_DATA_ROOT 配置；依赖见 requirements.txt。
