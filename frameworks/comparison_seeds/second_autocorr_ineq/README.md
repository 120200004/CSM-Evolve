# SecondAutocorrIneq 比较初始程序

本目录的三个程序来自 CSM-Evolve 初始算法库，供 EoH、OpenEvolve 和 CodeEvolve 的同编号搜索使用。接口为 construct_function()；目标是评估器定义的 C2，越大越好。程序包含 EVOLVE 标记，不依赖 CSM-Evolve 搜索目录。

- run_01.py：initial_16_sigma_collapse_hybrid，归档初始化 C2 为 0.8582573373325698。
- run_02.py：initial_08_random_restart_local_search，归档初始化 C2 为 0.8531538001633399。
- run_03.py：initial_01_multi_gaussian_differential_evolution，归档初始化 C2 为 0.850613105585371。

这些数值来自三个比较框架各自保存的初始化记录，不代表候选在后续搜索中的表现。初始程序选择由各 run_benchmark.py 或 EoH 的 run.py 通过 --run 指定。

四框架的三次搜索均保存 30 个正式代。逐代记录位于发布根目录 data/raw/frameworks/search_history/<framework>/second_autocorr_ineq.json，原生材料位于 data/raw/frameworks/native/。共同协议见 [experiment_protocol.md](../../experiment_protocol.md)。
