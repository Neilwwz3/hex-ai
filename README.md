# Hex AI

11×11 Hex 对弈与训练实验。当前主线是迭代加深 Alpha-Beta 与连接距离启发式，PPO、MCTS 和早期网络保留作实验对照。

## 本地试跑

在仓库根目录使用装有 NumPy 的 Python 环境。

```sh
python Group114514/test_ab.py 1 0.1
```

该命令与随机、桥接、Dijkstra、Alpha-Beta 四类对手各下一局。正式实验需要更长的单步时间。训练路线的额外依赖见 [requirements.txt](Group114514/requirements.txt)。

## 目录

- [主引擎](Group114514/hex_ab.py)、[棋规](Group114514/hex_rules.py) 与 [比赛入口](Group114514/ABAgent.py) 在 Group114514。训练数据和检查点保留原相对路径。
- [实验回顾](experiments/overview.md) 记录了路线取舍和联合验收结果。experiments 另有评测、不同版本、模型检查点和 HTML 演示。
- agents/Group6 保留早期实现。index-version 保留归档前 Git 暂存区与工作目录不同的三份文件，用于版本对照。
- notes 为历史笔记，路径和还原命令只反映原工程。外部课程引擎、第三方测试对手和比赛日志不随库发布。依赖课程框架的比赛脚本需自行提供对应环境。
