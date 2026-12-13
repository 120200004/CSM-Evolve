# SecondAutocorrIneq 初始算法库

algorithms/ 保存 15 个初始程序。[algorithm_sources.json](algorithm_sources.json) 登记保留的九个原种子、六个改写种子以及替换理由。任务入口为 construct_function()，返回用于计算 C2 的有限、非负、非全零序列；C2 越大越好。优化器内部可使用不同分辨率，最终评分始终针对实际返回序列。

本任务评估器采用零边界分段线性积分定义，CSM-Evolve 的任务实现使用 FFT 卷积与向量求和计算相应指标。评分实现见 ../system_code/core/evaluator.py；初始化与搜索入口为 ../system_code/main.py。三个搜索使用相同的初始程序集合，并分别保存运行状态。

认知状态由算法描述、淘汰算法描述与评价信息形成。Crossover 先确定两个父代并制定融合策略，再生成程序；Mutation 根据瓶颈制定独立优化器策略；Greedy 直接改进当前最优程序。具体提示词和输入由 ../system_code/ 构造。

程序生成保留完整源码并检查语法及无必需参数的 construct_function() 接口。重试携带待修正输出；不补写缺失的导入或辅助函数。每代历史保存对应的最好分数、程序和序列；同代继续改进时更新该记录，无改进则延续已有最优。历史最优记录与是否成功入库分别处理，见 ../system_code/framwork/csm_evolve.py。

三个搜索均保存 30 个正式代。逐代汇总位于发布根目录 data/raw/frameworks/search_history/CSM-Evolve/second_autocorr_ineq.json，原生检查点与候选源码位于 data/raw/frameworks/native/CSM-Evolve/task_sources/SecondAutocorrIneq/。共同协议见 [frameworks/experiment_protocol.md](../../../../experiment_protocol.md)。
