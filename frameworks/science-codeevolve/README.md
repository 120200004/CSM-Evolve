# CodeEvolve 的九任务适配

本目录提供九任务比较实际使用的 CodeEvolve 实现。入口为 [run_benchmark.py](run_benchmark.py)，任务输入和评估器位于 problems/alphaevolve_math_problems/。

入口接收任务名及 --run 1、2 或 3。--init-only 生成初始化检查点；正式运行复用相应初始化并按已有岛检查点恢复。默认使用十个岛，实验设置由入口与 configs/templates/config_qwen.yaml 共同确定。输出必须位于本框架 runs/ 内。

依赖见 [pyproject.toml](pyproject.toml) 和 [environment.yml](environment.yml)，许可见 [LICENSE](LICENSE)。共同设置、原始目标与框架内部评分的区别，以及归档位置见[九任务说明](../README.md)和[实验协议](../experiment_protocol.md)。
