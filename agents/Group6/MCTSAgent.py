import socket
import numpy as np
import random
import time
import torch
import os
from tqdm import tqdm

from NeuralNetwork import NeuralNetwork

try:
    import torch_directml
    _HAS_DIRECTML = True
except Exception:
    # 在某些环境下 torch_directml 可能存在实现问题，直接回退到 CUDA/CPU
    torch_directml = None
    _HAS_DIRECTML = False

# MCTS 树中的节点
class MCTSNode:
    """蒙特卡洛搜索树中的一个节点。"""
    def __init__(self, parent=None, prior_p=1.0):
        self.parent = parent  # 父节点
        self.children = {}  # 从走法到MCTSNode的映射
        self.visits = 0  # 访问次数
        self.Q = 0  # 该节点的平均行动价值 (Action Value)
        self.P = prior_p  # 先验概率，由神经网络的策略头提供

    # 扩展节点，为所有合法的走法创建子节点
    def expand(self, policy, board, player_color):
        """通过为所有合法走法创建子节点来扩展该节点。"""
        for move, prob in policy.items():
            if move not in self.children:
                # 为子节点创建一个新的棋盘状态
                new_board = board.copy()
                new_board[move[0]][move[1]] = player_color
                self.children[move] = MCTSNode(parent=self, prior_p=prob)

    # 使用PUCT公式选择最佳子节点
    def select(self, c_puct):
        """使用PUCT公式选择最佳子节点。"""
        return max(self.children.items(), key=lambda item: item[1].get_value(c_puct))

    # 计算此节点的PUCT值
    def get_value(self, c_puct):
        """计算此节点的PUCT值。"""
        # PUCT (Polynomial Upper Confidence Trees) 公式是AlphaGo Zero中的关键
        # 它在探索（exploration）和利用（exploitation）之间取得平衡
        # Q是利用项，代表当前已知最好的选择
        # U是探索项，代表那些访问次数少但可能有潜力的选择
        
        # 如果一个节点从未被访问过，我们给它一个很高的探索值，优先探索它
        if self.visits == 0:
            return self.P * np.sqrt(self.parent.visits - 1)
        
        # PUCT公式: Q + c_puct * P * sqrt(parent_visits) / (1 + visits)
        U = c_puct * self.P * np.sqrt(self.parent.visits) / (1 + self.visits)
        return self.Q + U

    # 用叶子节点的评估结果更新节点
    def update(self, leaf_value):
        """用叶子节点的评估结果更新节点。"""
        self.visits += 1
        # 新的Q值是所有访问的平均值
        self.Q += (leaf_value - self.Q) / self.visits

    # 将叶子节点的价值反向传播到树上
    def backpropagate(self, leaf_value):
        """将叶子节点的价值反向传播到树上。"""
        # 如果有父节点，则递归地对父节点进行反向传播
        if self.parent:
            # 对于父节点来说，这个价值是对手视角的值，所以取负
            self.parent.backpropagate(-leaf_value)
        self.update(leaf_value)

    # 判断是否是叶子节点
    def is_leaf(self):
        return len(self.children) == 0


# 由神经网络驱动的MCTS Agent
class MCTSAgent:
    """由神经网络驱动的MCTS Agent。"""
    HOST = "127.0.0.1"
    PORT = 1234

    def __init__(self, board_size=11, time_limit=5.0, max_iterations=1000, model_path=None, c_puct=1.0):
        self.board_size = board_size
        self.time_limit = time_limit  # 每步的时间限制
        self.max_iterations = max_iterations  # MCTS的最大迭代次数
        self.c_puct = c_puct  # PUCT公式中的探索常数

        # 默认从与本文件同级的 models 目录加载模型
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "models", "model_0.pth")

        self.board = np.full((self.board_size, self.board_size), '0', dtype=str)
        self.colour = None
        self.turn_count = 0
        
        # 自动选择设备：DirectML -> CUDA -> CPU
        if _HAS_DIRECTML:
            self.device = torch_directml.device()
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"Using device: {self.device}")
        self.model = NeuralNetwork(self.board_size).to(self.device)
        
        # 如果提供了模型路径，则加载预训练的模型
        if model_path and os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print("No model found, using a randomly initialized network.")
        self.model.eval() # 设置为评估模式，这会关闭dropout等训练特有的层

    # 主游戏循环
    def run(self):
        """主游戏循环。"""
        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.s.connect((self.HOST, self.PORT))
        try:
            while True:
                data = self.s.recv(1024)
                if not data: break
                if self.interpret_data(data): break
        finally:
            self.s.close()

    # 解析从游戏引擎接收到的消息
    def interpret_data(self, data):
        messages = data.decode("utf-8").strip().split("\n")
        messages = [x.split(";") for x in messages]
        for s in messages:
            if s[0] == "START":
                self.board_size = int(s[1])
                self.colour = s[2]
                self.board = np.full((self.board_size, self.board_size), '0', dtype=str)
                self.turn_count = 0
                if self.colour == "R":
                    self.make_move()
            elif s[0] == "END":
                return True
            elif s[0] == "CHANGE":
                if s[3] == "END": return True
                if s[1] == "SWAP":
                    self.colour = self.opp_colour()
                else:
                    action = [int(x) for x in s[1].split(",")]
                    self.board[action[0]][action[1]] = self.opp_colour()
                if s[3] == self.colour:
                    self.make_move()
        return False

    # 将棋盘转换为神经网络可以处理的张量
    def _get_board_tensor(self, board):
        """将棋盘转换为神经网络可以处理的张量。"""
        # 1代表当前玩家，-1代表对手，0代表空
        player_perspective_board = np.zeros((self.board_size, self.board_size), dtype=np.float32)
        for r in range(self.board_size):
            for c in range(self.board_size):
                if board[r, c] == self.colour:
                    player_perspective_board[r, c] = 1.0
                elif board[r, c] != '0':
                    player_perspective_board[r, c] = -1.0
        return torch.from_numpy(player_perspective_board).to(self.device)

    # 使用NN-MCTS决定并执行一步棋
    def make_move(self):
        """使用由神经网络引导的MCTS来决定并执行一步棋。"""
        print(f"{self.colour} making move with NN-MCTS. Turn: {self.turn_count}")
        
        # 红方第一步通常下在中间
        if self.turn_count == 0 and self.colour == "R":
            move = (self.board_size // 2, self.board_size // 2)
            self.execute_move(move)
            return

        best_move = self.mcts_search()
        self.execute_move(best_move)

    # 运行MCTS搜索来找到最佳走法
    def mcts_search(self):
        """运行MCTS搜索来找到最佳走法。"""
        root = MCTSNode()
        
        # --- 初始扩展根节点 ---
        # 首先，用神经网络评估当前局面，获取策略和价值
        board_tensor = self._get_board_tensor(self.board)
        with torch.no_grad(): # 不计算梯度，因为我们只是在做推理
            policy_logits, value = self.model(board_tensor)
        
        # 获取经过掩码处理的策略（过滤掉非法走法）
        policy = self._get_masked_policy(policy_logits)
        # 扩展根节点
        root.expand(policy, self.board, self.colour)
        
        start_time = time.time()
        iterations = 0
        with tqdm(total=self.max_iterations, desc="NN-MCTS iterations") as pbar:
            while (time.time() - start_time < self.time_limit and iterations < self.max_iterations):
                node = root
                current_board = self.board.copy()
                current_player = self.colour

                # --- MCTS的四个步骤 ---
                # 1. 选择 (Selection)
                # 从根节点开始，根据PUCT值向下走到一个叶子节点
                while not node.is_leaf():
                    move, node = node.select(self.c_puct)
                    current_board[move[0]][move[1]] = current_player
                    current_player = 'B' if current_player == 'R' else 'R'

                # 2. 扩展 (Expansion) & 评估 (Evaluation)
                # 当我们到达一个叶子节点，就用神经网络评估它
                board_tensor = self._get_board_tensor(current_board)
                with torch.no_grad():
                    policy_logits, leaf_value = self.model(board_tensor)
                
                # 如果游戏还没结束，就扩展这个叶子节点
                if not self.check_game_over(current_board, 'R') and not self.check_game_over(current_board, 'B'):
                    policy = self._get_masked_policy(policy_logits, current_board)
                    node.expand(policy, current_board, current_player)
                
                # 3. 反向传播 (Backpropagation)
                # 将神经网络给出的价值评估结果沿着路径传回根节点
                node.backpropagate(leaf_value.item())
                
                iterations += 1
                pbar.update(1)

        # 搜索结束后，选择被访问次数最多的走法作为最佳走法
        return max(root.children.items(), key=lambda item: item[1].visits)[0]

    # 过滤掉非法走法，并重新归一化策略
    def _get_masked_policy(self, policy_logits, board=None):
        """过滤掉非法走法，并重新归一化策略。"""
        if board is None:
            board = self.board
            
        # 将神经网络输出的logits转换为概率分布
        policy = torch.softmax(policy_logits, dim=1).squeeze(0)
        
        # 获取所有合法走法
        legal_moves = self.get_legal_moves(board)
        # 创建一个掩码，合法位置为1，非法位置为0
        mask = torch.zeros_like(policy)
        
        legal_indices = [m[0] * self.board_size + m[1] for m in legal_moves]
        mask[legal_indices] = 1.0
        
        # 应用掩码
        masked_policy = policy * mask
        
        # 重新归一化，使得所有合法走法的概率和为1
        if torch.sum(masked_policy) > 0:
            masked_policy /= torch.sum(masked_policy)
        else: # 如果所有合法走法的概率都为0，则赋予均匀概率
            masked_policy = mask / torch.sum(mask)

        # 返回一个从走法到概率的字典
        return {move: masked_policy[move[0] * self.board_size + move[1]].item() for move in legal_moves}

    # 获取当前棋盘上的所有合法走法
    def get_legal_moves(self, board):
        moves = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if board[i][j] == '0':
                    moves.append((i, j))
        return moves

    # 执行并发送走法
    def execute_move(self, move):
        self.s.sendall(bytes(f"{move[0]},{move[1]}\n", "utf-8"))
        self.board[move[0]][move[1]] = self.colour
        self.turn_count += 1
        print(f"Executed move: {move}")

    # 获取对手的颜色
    def opp_colour(self):
        return 'B' if self.colour == 'R' else 'R'

    # 检查游戏是否被给定玩家赢得
    def check_game_over(self, board, player):
        """检查游戏是否被给定玩家赢得。"""
        size = len(board)
        visited = set()
        
        if player == 'R':
            for i in range(size):
                if board[i][0] == 'R' and self.dfs_check(board, i, 0, 'R', visited):
                    return True
        else:
            for j in range(size):
                if board[0][j] == 'B' and self.dfs_check(board, 0, j, 'B', visited):
                    return True
        return False

    # 使用深度优先搜索检查连通性
    def dfs_check(self, board, x, y, player, visited):
        size = len(board)
        if not (0 <= x < size and 0 <= y < size) or (x, y) in visited or board[x][y] != player:
            return False
        
        visited.add((x, y))
        
        if (player == 'R' and y == size - 1) or (player == 'B' and x == size - 1):
            return True
            
        neighbors = [(x-1, y), (x+1, y), (x, y-1), (x, y+1), (x-1, y+1), (x+1, y-1)]
        
        for nx, ny in neighbors:
            if self.dfs_check(board, nx, ny, player, visited):
                return True
        return False

if __name__ == "__main__":
    # 创建并运行agent，设置了10秒的思考时间和500次MCTS迭代
    agent = MCTSAgent(time_limit=10.0, max_iterations=500)
    agent.run()
