# OpenEvolve 的九任务适配

本目录提供九任务比较实际使用的 OpenEvolve 实现。实验入口为 [run_benchmark.py](run_benchmark.py)，候选评价由 benchmark_evaluator.py 与任务评估器完成。入口接收任务名、--run 1、2 或 3，支持 --init-only，并按已有检查点恢复。

正式任务的初始程序由运行编号或圆堆积专用包装器选定。依赖见 [pyproject.toml](pyproject.toml)，许可见 [LICENSE](LICENSE)。共同设置、数据位置及统计口径分别见[九任务说明](../README.md)和[实验协议](../experiment_protocol.md)；运行时使用本目录实际配置与适配入口。
