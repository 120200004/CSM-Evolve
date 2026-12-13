# 九项约束连续任务的框架比较

本目录比较 CSM-Evolve、EoH、OpenEvolve 和 CodeEvolve 在九项约束连续任务上的框架搜索。任务案例用于验证认知状态引导机制；任务目标、筛选指标与计算预算由实验实现分别规定。共同设置与补充表 S1 的计算见 [experiment_protocol.md](experiment_protocol.md)。

## 实现与任务输入

- CSM-Evolve/task_sources/：九个任务各自的框架实现、初始算法库和评估器。
- EoH/examples/continuous_optimization/：EoH 的九任务适配入口。
- openevolve/：OpenEvolve 实现、适配、提示词与配置。
- science-codeevolve/：CodeEvolve 实现，以及比较入口引用的任务输入和评估器。
- comparison_seeds/：按任务和运行编号保存的初始程序。
- run_circle21.py、run_circle26.py：圆堆积任务的专用初始化与搜索包装器。
- experiment_logs/：原生记录的历史导出与曲线绘制程序。

各模块保留自身依赖及许可文件。相同运行编号的比较框架使用对应任务的同一初始程序；选择和接口适配见各入口及专用包装器。

## 正式入口

- CSM-Evolve：CSM-Evolve/task_sources/<任务>/system_code/main.py。
- EoH：EoH/examples/continuous_optimization/run.py。
- OpenEvolve：openevolve/run_benchmark.py。
- CodeEvolve：science-codeevolve/run_benchmark.py。

比较入口接受任务名和 --run 1、2 或 3。初始化选项、输出限制及恢复方式由对应入口定义。run_circle21.py 为所选框架依次执行三次运行；run_circle26.py 默认执行初始化，增加 --search 才进行正式搜索。不要将两个包装器的默认动作混用。

CSM-Evolve 的通用库更新按任务指标判断：Crossover 要求优于当前最差成员；Mutation 有空位时接纳有效候选，满库时要求优于当前最差成员；Greedy 严格改进当前最优成员后替换它。具体执行分别在各任务的 system_code/framwork/csm_evolve.py 与 system_code/algorithm_library/manager.py 中，替换后的描述与评价信息由淘汰算法描述库保留。

## 已有记录与新结果

发布根目录 data/raw/frameworks/search_history/<framework>/<task>.json 保存 36 份逐代汇总，每份包含三次独立搜索。其引用的原生记录位于 data/raw/frameworks/native/，逐文件登记在 [../data/MANIFEST.json](../data/MANIFEST.json)。原生记录与新运行产物不放在代码目录中提交。

新搜索使用各框架原生运行目录。experiment_logs/update_search_histories.py 从相应原生运行记录导出到 frameworks/experiment_logs/search_history/。experiment_logs/plot_search_convergence.py 默认读取归档的 search_history/；绘制新导出结果时将 FRAMEWORK_HISTORY_ROOT 指向新目录。图像默认写入 outputs/frameworks/convergence_curves/，可用 FRAMEWORK_FIGURE_ROOT 指定。绘图前须配置项目内可写的 MPLCONFIGDIR。

发布根目录的 python -B scripts/verify_release.py 检查文件、语法和索引；增加 --with-data 还核对完整归档及 108 次搜索的汇总结构。该入口不运行搜索、历史导出或模型请求。
