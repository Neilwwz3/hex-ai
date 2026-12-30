import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义神经网络模型，它将作为MCTS的大脑。
# 这个网络接收棋盘状态作为输入，并输出两样东西：
# 1. 策略(Policy): 一个概率分布，表示在棋盘上每个可能位置落子的“好坏”程度。
# 2. 价值(Value): 一个单一数值，评估当前局面对当前玩家的胜率。
class NeuralNetwork(nn.Module):
    def __init__(self, board_size=11):
        super(NeuralNetwork, self).__init__()
        self.board_size = board_size
        
        # --- 共享的卷积层 ---
        # 卷积网络(CNN)非常擅长从像棋盘这样的网格数据中提取空间特征。
        # 我们使用两个卷积层来处理输入的棋盘状态。
        
        # 输入通道为1 (我们只关心棋子位置)，输出通道为64，卷积核大小为3x3，padding=1保持尺寸不变。
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        # 输入通道为64 (来自上一层)，输出通道为128。
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # --- 策略头 (Policy Head) ---
        # 策略头负责预测最佳的下一步走法。
        
        # 使用一个1x1的卷积层来减少通道数，为全连接层做准备。
        self.policy_conv = nn.Conv2d(128, 4, kernel_size=1)
        # 全连接层，将卷积特征映射到棋盘上的每一个点，输出一个代表落子概率的向量。
        self.policy_fc = nn.Linear(4 * board_size * board_size, board_size * board_size)
        
        # --- 价值头 (Value Head) ---
        # 价值头负责评估当前局面的胜率。
        
        # 同样，使用一个1x1的卷积层来减少通道数。
        self.value_conv = nn.Conv2d(128, 2, kernel_size=1)
        # 第一个全连接层，将卷积特征转换成一个更小的向量。
        self.value_fc1 = nn.Linear(2 * board_size * board_size, 256)
        # 第二个全连接层，输出一个单一的数值，代表胜率。
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        # `forward`函数定义了数据在网络中的流动方式。
        
        # 确保输入张量的形状是 (batch_size, channels, height, width)。
        x = x.view(-1, 1, self.board_size, self.board_size)
        
        # 通过两个卷积层，并使用ReLU激活函数来增加非线性。
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # --- 计算策略 ---
        policy = F.relu(self.policy_conv(x))
        # 将特征图展平，为全连接层做准备。
        policy = policy.view(-1, 4 * self.board_size * self.board_size)
        policy = self.policy_fc(policy)
        # 使用log_softmax输出对数概率，这在训练中通常更稳定。
        policy = F.log_softmax(policy, dim=1)
        
        # --- 计算价值 ---
        value = F.relu(self.value_conv(x))
        # 同样将特征图展平。
        value = value.view(-1, 2 * self.board_size * self.board_size)
        value = F.relu(self.value_fc1(value))
        # 使用tanh激活函数将输出值限制在-1到1之间，代表从必败到必胜。
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value
