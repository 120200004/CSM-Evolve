# CEC2022 十维验证案例

本目录使用 CEC2022 单目标基准的 12 个十维函数验证 CSM-Evolve。框架为每个函数搜索优化器，再对该函数选定的固定优化器进行独立评估。认知状态形成与三条生成路径的实现见 [csm_evolve/framework.py](csm_evolve/framework.py)，任务配置见 [config/experiment.json](config/experiment.json)。

## 搜索与最终评估

框架配置为每函数最多 30 代、15 个初始优化器和容量为 30 的算法库。候选筛选要求十次有效运行；每次最多 200,000 次函数评估，时间上限为 600 秒。比较先使用平均终点误差，误差差值不超过 1e-12 时再比较平均终止函数评估次数（FEterm），较小者优先。两项均满足持平条件才视为持平。

筛选的有效性、失败处理与统计实现分别见 [csm_evolve/evaluation.py](csm_evolve/evaluation.py) 和 [csm_evolve/library.py](csm_evolve/library.py)。未完成共同筛选协议的候选不能入库；与算法库现有成员源码结构重复的候选也会被拒绝。

最终评估使用每函数选定的一个优化器，进行 30 次运行，每次最多 200,000 次函数评估、600 秒。目标误差为 1e-8，达标运行的终点误差按该阈值记录。最终评估与四种公开基线的运行记录按终点误差、FEterm 排序并计算每函数比较得分，见 [tools/selected_evaluation.py](tools/selected_evaluation.py)。筛选中的平均值比较与最终评估的逐运行排名分别计算。

[protocol.json](protocol.json) 保留各函数实际完成代数、选定候选及来源：F3、F5、F12 分别保存至第 7、10、29 代，其余保存至第 30 代；12 个固定优化器均有 30 次最终评估记录。实际完成代数与配置上限分开列示。

## 算法库更新

这里沿用通用规则的路径划分、比较对象和容量处理，并允许持平候选入库。“持平”指平均终点误差差值不超过 1e-12，且平均 FEterm 相等；平均 FEterm 更小仍属于改进。

- Crossover 与当前最差成员比较。候选更优或持平时，有空位则加入，满库则替换当前最差成员。
- Mutation 有空位时接纳有效候选；满库时要求候选优于或持平当前最差成员，再替换该成员。
- Greedy 与当前最优成员比较。严格改进时替换当前最优成员；持平时保留当前最优成员，有空位则加入候选，满库则替换其余成员中表现最差者。较差候选拒绝。

任何持平替换都不能移除当前最优成员。若 Crossover 或 Mutation 的持平替换原本指向当前最优成员，则改选其余成员中最差者；若没有可替换成员，拒绝候选。Greedy 同样在没有空位且没有其他成员可替换时拒绝持平候选。被替换成员的描述及评价信息保留在淘汰算法描述库中。

这些规则直接对应 [CSMLibrary.acceptance() 与 commit_candidate()](csm_evolve/library.py)，相关边界案例见 [tests/test_system.py](tests/test_system.py)。该设置用于 CEC2022 案例的候选管理。

## 文件与数据

- main.py：系统检查、初始算法筛选、搜索、恢复和最终比较入口。
- algorithm_library/initial/：15 个初始优化器及索引。
- generated_algorithms/F01.py 至 F12.py：各函数用于最终评估的固定优化器。
- tools/verify_package.py：读取并核对固定源码、候选来源、搜索进度与最终统计。
- tools/evaluate_retained.py：按函数重新评估对应固定优化器。
- tools/export_public_results.py：从四种公开基线的原始矩阵导出逐运行记录与汇总。
- tests/：框架、准入、评估与固定优化器入口的测试。
- requirements.txt：依赖的最低版本声明。

输入默认位于发布根目录 data/raw/cec2022/：cec2022_reference/ 保存基准实现和 input_data/；public_results/ 保存公开基线；evidence/F01/ 至 F12/ 保存候选及最终评估依据；search/F01/ 至 F12/ 保存框架历史与运行配置。完整归档不进入 Git，清单见 [../data/MANIFEST.json](../data/MANIFEST.json)。

输入与输出根目录分别由 CEC2022_DATA_ROOT、CEC2022_OUTPUT_ROOT 配置，默认输出为发布根目录 outputs/cec2022/，实现见 [csm_evolve/paths.py](csm_evolve/paths.py)。模型密钥、服务地址和各阶段模型的环境变量名由 config/experiment.json 指定。

## 运行

配置依赖与完整输入后，在本目录执行：

~~~bash
python -B -m tools.verify_package
python -B main.py --check
python -B -m unittest discover -s tests
~~~

第一条核对已有材料；第二条用短预算执行基准及初始优化器接口检查；第三条运行测试。它们不调用模型。测试及程序运行可能创建本地运行产物。

重新评估 F2 的固定优化器：

~~~bash
python -B -m tools.evaluate_retained --function-id 2 --output-dir ../outputs/cec2022/retained_F02
~~~

该入口使用基准种子文件中对应函数的 30 个种子；实际结果写入所给目录下的 F02/，该子目录须为空。--all-functions 依次评估 12 个函数。完整搜索及初始筛选的参数见 python -B main.py --help；现有结果及其来源不因重新运行而自动改写。
