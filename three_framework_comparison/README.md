# ch150 上的框架搜索比较

本目录比较 CSM-Evolve、LLaMEA 和 ReEvo 在同一 TSP 实例上的搜索过程，用于验证认知状态引导框架。搜索为每框架三次、每次 30 代；初始化与正式搜索分别记录。设置及补充表 S2 的计算见 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)。

## 实现与证据

- [run_csm.py](run_csm.py)、[run_llamea.py](run_llamea.py)、[run_reevo.py](run_reevo.py)：三个实验入口及初始化适配。
- [protocol.py](protocol.py)、candidate_worker.py、reevo_worker.py：实例读取、固定种子、巡回合法性与闭环长度计算。
- csm_evolve/：CSM-Evolve 实现与 15 个初始优化器。
- llamea/LLaMEA-main/、reevo/reevo-main/：比较入口实际调用的框架实现、依赖及许可。
- generated_algorithms/：已保存的比较框架候选源码。
- [figures/figure4.tex](figures/figure4.tex)：图 4 源文件及逐代数据。
- validation/：候选评估接口检查程序。

归档位于发布根目录 data/raw/three_framework_comparison/evidence/search/。图 4 使用 CSM-Evolve 三份 generation_summary.csv、LLaMEA 与 ReEvo 各三份 search_checkpoint.json，并从 ReEvo 的 run.log 读取初始化信息。第 13 代生成案例位于其中 csm_evolve/ch150_run2/search_run/，包含诊断、策略、候选评价、入库日志、算法描述与 Greedy 程序。

输入与输出分别由 TSPLIB_DATA_ROOT、COMPARISON_OUTPUT_ROOT 指定，默认是 data/raw/tsplib/ 和 outputs/three_framework_comparison/。39 实例的固定优化器评估另见 [TSP 说明](../tsp/README.md)。

## 运行顺序

在本目录查看入口配置：

~~~bash
python -B run_csm.py --dry-run
python -B run_llamea.py --dry-run
python -B run_reevo.py --dry-run
~~~

这三条只使用标准库输出配置，不运行优化器、不调用模型。正式运行需要完整输入、各框架依赖及 TAIGW_API_KEY、COMPARISON_MODEL。

先执行 python -B run_csm.py --init-only，生成第 0 代工作库，其位置为输出根目录 search/csm_evolve/ch150/search_run/algorithm_library_workspace/。该库供 LLaMEA 三次初始化及 CSM-Evolve 第 2、3 次搜索复用；复用入口要求初始 15 个成员及其评分仍在库中，因此应在 CSM-Evolve 第一次正式搜索更新该库之前完成复用初始化。

不带 --repeat 对应第一次搜索，--repeat 2 和 --repeat 3 对应另外两次。ReEvo 按自身流程初始化，不读取该 CSM-Evolve 工作库。具体调用与恢复条件直接见三个入口。
