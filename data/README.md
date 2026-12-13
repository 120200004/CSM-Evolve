# 实验数据与结果依据

本目录将随代码提供的演示输入与完整实验归档分开保存。数据用于核对论文中的实验设置和结果，不改变 CSM-Evolve 的认知状态引导机制。

## 文件位置

- demo/ch150.tsp：TSP 单次演示的实例。
- demo/recob_csm_agent/agnp_trial_00.json：固定 AgNP 优化器演示所需的初始观测和可行候选输入。
- raw/tsplib/：TSP 优化器评估与 ch150 框架比较共用的 39 个实例。
- raw/tsp/：生成优化器评估、文献基线与 tsp225 消融的记录。
- raw/cec2022/：基准实现和输入、公开基线、搜索记录及最终评估。
- raw/three_framework_comparison/：ch150 三框架比较及生成案例记录。
- raw/frameworks/：九任务四框架的逐代汇总与原生记录。
- raw/bbob_cognitive_state_ablation/：四个 BBOB 地形的共享初始化、完整搜索记录和最终优化器，供 [BBOB 模块](../bbob/README.md) 复现图表。该归档保存在本地。
- raw/search_activity/native/：补充表 S1、S2 的21次搜索原始请求与用量记录。
- raw/recob_csm_agent/：五项科学与工程任务的实验记录、固定代理模型、任务配置和基线历史。

[MANIFEST.json](MANIFEST.json) 分别用 files 登记演示文件、external_files 登记本地完整归档；条目给出路径、字节数、SHA-256、来源或用途说明及许可信息。完整归档清单共登记 42,072 个文件，包括 BBOB 的 20,063 个文件及搜索活动的 1,784 个原始记录文件。其 DOI 字段当前为空。

## 读取与核对

raw/ 不进入代码仓库，使用相关实验入口前须按清单配置输入。各模块的输入环境变量、记录字段和统计口径见[发布包总说明](../README.md)链接的实验文档。运行产物写入 outputs/ 或对应框架的原生运行目录；raw/ 用于保留已有实验依据。

在发布根目录执行 python -B scripts/verify_release.py --with-data，可读取并核对清单中的归档文件。该检查不生成新的实验结果。

## 压缩发布包的数据恢复

压缩发布包将 raw/ 的七个实验模块分别保存为内部 ZIP。先解压外层发布包，再将 raw/ 中各 ZIP 解压到同一 raw/ 目录；内部 ZIP 已包含模块目录，勿额外增加一层目录。search_activity/ 中的原始记录直接随外层包提供，无需另行解压。恢复全部七个模块并保留 search_activity/ 后，再执行上述 --with-data 校验。清单中的路径和校验值均对应解压后的原始文件。
