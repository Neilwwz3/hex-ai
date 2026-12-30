# Hex游戏神经网络训练指南

## 环境准备

1. **安装依赖**：
   ```bash
   pip install -r requirements.txt
   ```

2. **可选：安装DirectML（AMD GPU加速）**：
   ```bash
   pip install torch-directml
   ```

## 训练模式

### 1. 快速测试训练（推荐初次使用）

运行快速训练脚本：
```bash
python quick_train.py
```

这个脚本会：
- 生成10局自博弈数据
- 训练3个epoch
- 自动保存模型和数据

### 2. 完整训练循环

运行交互式训练脚本：
```bash
python train.py
```

选择模式1，会进行多轮自博弈→训练循环。

### 3. 自定义训练

直接使用Trainer类：
```python
from agents.Group114514.Trainer import Trainer

trainer = Trainer(
    num_epochs=10,      # 训练轮数
    batch_size=64,      # 批大小
    lr=0.001           # 学习率
)

# 生成训练数据
data = trainer.self_play(num_games=50)

# 保存数据
trainer.save_training_data_to_csv(data, "my_data.csv")

# 训练模型
trainer.train(data)
```

## 文件结构

训练后会创建以下文件：

```
./models/
├── model_0.pth              # 训练好的模型
├── model_1.pth
└── training_data/           # CSV训练数据
    ├── quick_train_data.csv
    └── iter_1_games_20.csv
```

## 运行训练好的Agent

训练完成后，可以用训练好的模型运行MCTS Agent：

```bash
python ./MCTSAgent.py
```

Agent会自动加载最新的模型文件。

## 参数调优建议

### 初级配置（测试用）：
- 自博弈局数：10-20
- 训练epoch：3-5
- 批大小：32-64

### 中级配置（正常训练）：
- 自博弈局数：50-100
- 训练epoch：10-20
- 批大小：64-128

### 高级配置（高性能训练）：
- 自博弈局数：200+
- 训练epoch：20-50
- 批大小：128-256
- 考虑添加数据增强、学习率调度等

## 数据管理

### 保存训练数据
```python
trainer.save_training_data_to_csv(data, "my_training_data.csv")
```

### 加载已有数据
```python
data = trainer.load_training_data_from_csv("my_training_data.csv")
trainer.train(data)  # 继续训练
```

### 合并多个数据文件
可以加载多个CSV文件的数据进行合并训练。

## 故障排除

### 常见问题

1. **ImportError: No module named 'torch'**
   - 安装PyTorch：`pip install torch torchvision`

2. **CUDA out of memory**
   - 减小batch_size
   - 或者切换到CPU训练

3. **训练很慢**
   - 检查是否正确使用了GPU
   - 考虑减少自博弈局数或训练epoch

### 性能监控

训练时会显示：
- 自博弈进度（tqdm进度条）
- 训练损失（每epoch的平均损失）
- 保存的文件路径

## 下一步

1. **评估模型**：用训练好的模型对战其他Agent
2. **数据增强**：添加棋盘旋转、镜像等数据增强
3. **超参数优化**：学习率调度、不同的网络架构等