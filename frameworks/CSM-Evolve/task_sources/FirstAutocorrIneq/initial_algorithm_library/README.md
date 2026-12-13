# FirstAutocorrIneq 初始算法库

algorithms/ 保存本任务的 15 个初始程序。[algorithm_sources.json](algorithm_sources.json) 登记其来源与校验值，problem_configurations.json 保存任务配置。目标为 C1，数值越小越好；程序输出由任务评估器计算，不以程序自行报告的分数代替评价。

运行入口为 ../system_code/main.py；每次搜索使用独立工作库。认知状态用于指导两个父代机制融合、瓶颈导向的结构创新与当前最优程序的直接改进。策略和程序生成的传入信息由 ../system_code/ 中的实现明确构造。

三个比较框架的对应初始程序保存在发布根目录 frameworks/comparison_seeds/first_autocorr_ineq/：run_01、run_02、run_03 分别对应 initial_08、initial_05、initial_02。各框架的初始化实测值保存在自己的记录中，不将一个框架的初始评分直接当作所有框架的评分。

四框架三次搜索均保存 30 个搜索代。逐代记录位于 data/raw/frameworks/search_history/<framework>/first_autocorr_ineq.json；CSM-Evolve 第 0 至 30 代检查点位于 data/raw/frameworks/native/CSM-Evolve/task_sources/FirstAutocorrIneq/c1_results/run_NN/。上述归档路径均相对于发布根目录。共同协议见发布根目录 [frameworks/experiment_protocol.md](../../../../experiment_protocol.md)。
