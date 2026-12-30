# COMP34111 环境设置指南

## 环境要求

本项目需要特定的 Python 环境来运行。**请使用 conda 创建独立环境 `comp34111-env`**，不要使用项目内的 venv 或全局安装依赖，以保持全局 Python 干净。

## 创建环境

### 方法1：使用conda和yml文件（推荐）

```bash
# 确保conda已安装和可用
conda --version

# 创建环境
conda env create -f environment.yml

# 激活环境
conda activate comp34111-env
```

### 方法2：手动创建环境

```bash
# 创建环境
conda create -n comp34111-env python=3.9

# 激活环境
conda activate comp34111-env

# 安装依赖
pip install -r Group114514/requirements.txt
```

### 方法3：仅当无法使用 conda 时

```bash
# 强烈建议先创建独立 venv，避免污染全局环境
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r Group114514/requirements.txt
```

## 验证环境

激活环境后，运行以下命令验证：

```bash
python --version  # 应该显示Python 3.9.x
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import numpy, tqdm; print('All imports successful')"
```

## 使用环境

### 每次使用前都要激活环境：

**Windows PowerShell:**
```powershell
# 激活环境
conda activate comp34111-env

# 运行训练
cd Group114514
python quick_train.py
```

**Windows CMD:**
```cmd
# 激活环境
conda activate comp34111-env

# 运行训练
cd Group114514
python quick_train.py
```

### 训练命令

```bash
# 激活环境后，在Group114514目录下运行

# 快速训练测试
python quick_train.py

# 完整训练
python train.py

# 运行训练好的智能体
python run_agent.py

# 测试对战
python ../test_match.py
```

## 环境信息

- **Python版本**: 3.9 (推荐)
- **PyTorch**: 2.0.0+
- **CUDA**: 如果有NVIDIA GPU，会自动使用
- **DirectML**: 如果有AMD GPU，会自动使用

## 故障排除

### 问题1: conda命令找不到
```bash
# 检查conda是否安装
where conda

# 如果没有安装，下载Miniconda:
# https://docs.conda.io/en/latest/miniconda.html
```

### 问题2: 环境激活失败
```bash
# 检查环境是否存在
conda env list

# 如果不存在，重新创建
conda env create -f environment.yml
```

### 问题3: 包安装失败
```bash
# 更新pip
pip install --upgrade pip

# 重新安装依赖
pip install -r Group114514/requirements.txt --force-reinstall
```

### 问题4: GPU不可用
```bash
# 检查PyTorch是否支持GPU
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# AMD GPU需要额外安装DirectML
pip install torch-directml
```

## 环境切换

```bash
# 退出当前环境
conda deactivate

# 切换到其他环境
conda activate other-env

# 查看所有环境
conda env list
```