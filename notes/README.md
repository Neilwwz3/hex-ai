# Hex游戏智能体项目

这个项目包含了Hex游戏的多种智能体实现，从基础的阿尔法贝塔剪枝到先进的神经网络+MCTS。

## 🚀 快速开始

### 1. 设置环境
```bash
# 创建conda环境（推荐）
conda env create -f environment.yml
conda activate comp34111-env

# 或者直接安装依赖
pip install -r Group114514/requirements.txt
```

### 2. 运行训练
```bash
cd Group114514
python quick_train.py
```

### 3. 测试对战
```bash
python ../test_match.py
```

📖 详细环境设置请参考 [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)

## 项目结构

```
├── Group114514/              # 主要的智能体和训练代码
│   ├── AlphaBetaAgent.py     # 传统的阿尔法贝塔剪枝智能体
│   ├── MCTSAgent.py          # 神经网络驱动的MCTS智能体
│   ├── NeuralNetwork.py      # AlphaGo风格的CNN网络
│   ├── Trainer.py            # 自博弈训练脚本
│   ├── quick_train.py        # 快速训练脚本
│   ├── train.py              # 交互式训练脚本
│   ├── run_agent.py          # 运行智能体脚本
│   ├── TRAINING_README.md    # 详细训练指南
│   ├── requirements.txt      # Python依赖
│   └── models/               # 训练好的模型文件
│       └── training_data/    # CSV格式的训练数据
├── Hex.py                    # Hex游戏规则
├── PlayableHex.md           # 游戏说明
└── README.md                # 本文件
```

## 快速开始

### 1. 安装依赖
```bash
cd Group114514
pip install -r requirements.txt
```

### 2. 运行阿尔法贝塔智能体
```bash
cd Group114514
python AlphaBetaAgent.py
```

### 3. 训练神经网络智能体
```bash
cd Group114514
python quick_train.py
```

### 4. 运行训练好的智能体
```bash
cd Group114514
python run_agent.py
```

## 智能体介绍

### AlphaBetaAgent (传统方法)
- 使用阿尔法贝塔剪枝算法
- 结合迪杰斯特拉算法评估局面
- 考虑虚拟连接和棋链分析

### MCTSAgent (现代方法)
- 基于蒙特卡洛搜索树(MCTS)
- 使用神经网络评估局面和选择走法
- 支持自动加载训练好的模型

## 训练系统

详细的训练指南请查看 `Group114514/TRAINING_README.md`。

### 主要特性
- 自博弈数据生成
- CSV格式数据保存/加载
- 自动设备选择 (DirectML -> CUDA -> CPU)
- 支持断点续训

## 文件说明

- `Group6/` - 原来的智能体代码（已整合到Group114514）
- `src/` - 游戏引擎代码
- `agents/` - 其他参考智能体（已清理）

## 测试智能体对战

项目包含了多种智能体用于测试：

### 🆚 **智能体类型**

**我们的智能体**：
- `agents/Group6/AlphaBetaAgent.py` - 阿尔法贝塔剪枝智能体
- `Group114514/MCTSAgent.py` - 神经网络+MCTS智能体

**测试智能体**：
- `agents/Group888/BestAgent.py` - Group888的最佳智能体
- `agents/TestAgents/` - 各种测试智能体 (rita, joni, jimmie, alice, bob)
- `agents/DefaultAgents/` - 默认智能体 (NaiveAgent, TimeoutAgent等)

### 🎮 **运行测试**

**使用测试脚本**：
```bash
python test_match.py
```

**手动运行对战**：
```bash
python src/main.py "python3 agents/Group6/AlphaBetaAgent.py" "python3 Group114514/MCTSAgent.py"
```

**直接运行智能体**：
```bash
# 启动游戏服务器
python src/main.py

# 然后在另一个终端运行智能体
python agents/Group6/AlphaBetaAgent.py  # 玩家1
python Group114514/MCTSAgent.py         # 玩家2
```

## 开发环境

- Python 3.8+
- PyTorch 2.0+
- 支持 AMD GPU (通过DirectML) / NVIDIA GPU (CUDA) / CPU