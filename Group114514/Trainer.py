import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import csv
from tqdm import tqdm

from NeuralNetwork import NeuralNetwork

# 在某些环境下 torch_directml 可能本身存在实现问题（即使成功 import 也会在内部抛出异常），
# 因此这里用广义 Exception 捕获，出错则直接回退到 CUDA/CPU。
try:
    import torch_directml
    _HAS_DIRECTML = True
except Exception:
    torch_directml = None
    _HAS_DIRECTML = False


class Trainer:
    def __init__(self, board_size=11, num_epochs=15, batch_size=64, lr=0.001, model_path='agents/Group6/models'):
        self.board_size = board_size
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model_path = model_path

        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)

        # 设备优先级：DirectML -> CUDA -> CPU
        if _HAS_DIRECTML:
            self.device = torch_directml.device()
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model = NeuralNetwork(self.board_size).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr)
        self.policy_loss_fn = torch.nn.KLDivLoss(reduction='batchmean')
        self.value_loss_fn = torch.nn.MSELoss()

    def _board_to_array(self, board, current_player):
        """将字符棋盘转换为当前玩家视角下的数值矩阵。"""
        arr = np.zeros((self.board_size, self.board_size), dtype=np.float32)
        for r in range(self.board_size):
            for c in range(self.board_size):
                if board[r, c] == current_player:
                    arr[r, c] = 1.0
                elif board[r, c] != '0':
                    arr[r, c] = -1.0
        return arr

    def _get_masked_policy(self, policy_log_probs, board):
        """
        从网络输出的 log 概率中，屏蔽掉非法落点并重新归一化。
        返回: { (r, c): prob } 字典。
        """
        # 将 log_softmax 输出还原为概率分布
        policy = torch.exp(policy_log_probs).squeeze(0)  # [N]

        legal_moves = self.get_legal_moves(board)
        mask = torch.zeros_like(policy)
        legal_indices = [m[0] * self.board_size + m[1] for m in legal_moves]
        if not legal_indices:
            # 没有合法棋步，返回空
            return {}
        mask[legal_indices] = 1.0

        masked_policy = policy * mask
        if torch.sum(masked_policy) > 0:
            masked_policy /= torch.sum(masked_policy)
        else:
            # 所有概率为 0，则均匀分布
            masked_policy = mask / torch.sum(mask)

        return {
            move: masked_policy[move[0] * self.board_size + move[1]].item()
            for move in legal_moves
        }

    def get_legal_moves(self, board):
        moves = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if board[i, j] == '0':
                    moves.append((i, j))
        return moves

    def check_game_over(self, board, player):
        """检查给定玩家是否已经连通。"""
        size = len(board)
        visited = set()

        if player == 'R':
            for i in range(size):
                if board[i, 0] == 'R' and self._dfs_check(board, i, 0, 'R', visited):
                    return True
        else:
            for j in range(size):
                if board[0, j] == 'B' and self._dfs_check(board, 0, j, 'B', visited):
                    return True
        return False

    def _dfs_check(self, board, x, y, player, visited):
        size = len(board)
        if not (0 <= x < size and 0 <= y < size) or (x, y) in visited or board[x, y] != player:
            return False

        visited.add((x, y))

        if (player == 'R' and y == size - 1) or (player == 'B' and x == size - 1):
            return True

        neighbors = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1), (x - 1, y + 1), (x + 1, y - 1)]
        for nx, ny in neighbors:
            if self._dfs_check(board, nx, ny, player, visited):
                return True
        return False

    def self_play(self, num_games=10):
        """
        使用当前网络进行自博弈，生成 (board, policy, value) 数据。
        board: 当前玩家视角的棋盘 (board_size x board_size 的 float32)
        policy: 对应 board_size*board_size 维的落子概率向量
        value: 从当前玩家视角看最终结果 (+1 胜, -1 负, 0 和)
        """
        self.model.eval()
        all_data = []

        for _ in range(num_games):
            board = np.full((self.board_size, self.board_size), '0', dtype=str)
            current_player = 'R'
            states = []
            policies = []
            players = []

            # 一局游戏
            while (not self.check_game_over(board, 'R')) and (not self.check_game_over(board, 'B')):
                board_arr = self._board_to_array(board, current_player)
                board_tensor = torch.from_numpy(board_arr).to(self.device)
                with torch.no_grad():
                    policy_log_probs, _ = self.model(board_tensor)

                policy_dict = self._get_masked_policy(policy_log_probs, board)
                if not policy_dict:
                    break

                # 生成策略向量
                policy_vec = np.zeros(self.board_size * self.board_size, dtype=np.float32)
                moves = list(policy_dict.keys())
                probs = np.array([policy_dict[m] for m in moves], dtype=np.float32)
                for (r, c), p in policy_dict.items():
                    idx = r * self.board_size + c
                    policy_vec[idx] = p

                # 按照概率采样一个落子
                move_idx = np.random.choice(len(moves), p=probs / probs.sum())
                move = moves[move_idx]
                board[move[0], move[1]] = current_player

                states.append(board_arr)
                policies.append(policy_vec)
                players.append(current_player)

                current_player = 'B' if current_player == 'R' else 'R'

            # 确定胜负
            if self.check_game_over(board, 'R'):
                winner = 'R'
            elif self.check_game_over(board, 'B'):
                winner = 'B'
            else:
                winner = None

            for s, p, pl in zip(states, policies, players):
                if winner is None:
                    v = 0.0
                else:
                    v = 1.0 if pl == winner else -1.0
                all_data.append((s, p, v))

        return all_data

    def save_training_data_to_csv(self, training_data, filename=None):
        """
        将训练数据保存为CSV格式。
        每行包含：展平的board数组 + policy数组 + value值

        Args:
            training_data: [(board, policy, value), ...]
            filename: CSV文件名，如果为None则自动生成
        """
        if not training_data:
            print("No training data to save.")
            return

        if filename is None:
            # 自动生成文件名
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_data_{timestamp}.csv"

        # 确保数据目录存在
        data_dir = os.path.join(self.model_path, "training_data")
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

        filepath = os.path.join(data_dir, filename)
        board_size_flat = self.board_size * self.board_size

        print(f"Saving {len(training_data)} training samples to {filepath}...")

        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)

            # 写表头
            header = []
            # board列
            for i in range(board_size_flat):
                header.append(f"board_{i}")
            # policy列
            for i in range(board_size_flat):
                header.append(f"policy_{i}")
            # value列
            header.append("value")

            writer.writerow(header)

            # 写数据行
            for board, policy, value in training_data:
                row = []
                # 展平board并转换为字符串列表
                row.extend(board.flatten().astype(str))
                # policy数组
                row.extend(policy.astype(str))
                # value值
                row.append(str(value))
                writer.writerow(row)

        print(f"Training data saved to {filepath}")

    def load_training_data_from_csv(self, filename):
        """
        从CSV文件加载训练数据。

        Args:
            filename: CSV文件名（相对于training_data目录）

        Returns:
            training_data: [(board, policy, value), ...]
        """
        data_dir = os.path.join(self.model_path, "training_data")
        filepath = os.path.join(data_dir, filename)

        if not os.path.exists(filepath):
            print(f"File {filepath} not found.")
            return []

        training_data = []
        board_size_flat = self.board_size * self.board_size

        print(f"Loading training data from {filepath}...")

        with open(filepath, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader)  # 跳过表头

            for row in reader:
                # 解析board
                board_start = 0
                board_end = board_size_flat
                board_flat = np.array([float(x) for x in row[board_start:board_end]], dtype=np.float32)
                board = board_flat.reshape((self.board_size, self.board_size))

                # 解析policy
                policy_start = board_end
                policy_end = policy_start + board_size_flat
                policy = np.array([float(x) for x in row[policy_start:policy_end]], dtype=np.float32)

                # 解析value
                value = float(row[-1])

                training_data.append((board, policy, value))

        print(f"Loaded {len(training_data)} training samples from {filepath}")
        return training_data

    def train(self, training_data):
        """Train the neural network with the collected data."""
        print(f"Starting training on {len(training_data)} samples...")

        # Convert data to tensors
        boards, policies, values = zip(*training_data)
        boards = torch.tensor(np.array(boards), dtype=torch.float32)
        policies = torch.tensor(np.array(policies), dtype=torch.float32)
        values = torch.tensor(np.array(values), dtype=torch.float32).unsqueeze(1)

        dataset = TensorDataset(boards, policies, values)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()  # Set model to training mode

        for epoch in range(self.num_epochs):
            total_loss = 0
            for b, (board_batch, policy_batch, value_batch) in enumerate(
                tqdm(dataloader, desc=f"Epoch {epoch + 1}/{self.num_epochs}")
            ):
                board_batch = board_batch.to(self.device)
                policy_batch = policy_batch.to(self.device)
                value_batch = value_batch.to(self.device)

                # Forward pass
                pred_policy, pred_value = self.model(board_batch)

                # Calculate loss
                policy_loss = self.policy_loss_fn(pred_policy, policy_batch)
                value_loss = self.value_loss_fn(pred_value, value_batch)
                loss = policy_loss + value_loss

                # Backward pass and optimization
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch + 1}, Average Loss: {total_loss / len(dataloader)}")

        self.save_model()

    def save_model(self, iteration=0):
        """Saves the current model weights."""
        filepath = os.path.join(self.model_path, f"model_{iteration}.pth")
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")

    def load_latest_model(self):
        """Loads the latest model from the model directory."""
        files = [f for f in os.listdir(self.model_path) if f.endswith('.pth')]
        if not files:
            print("No models found to load.")
            return 0

        latest_model = max(files, key=lambda f: int(f.split('_')[1].split('.')[0]))
        iteration = int(latest_model.split('_')[1].split('.')[0])

        filepath = os.path.join(self.model_path, latest_model)
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Loaded model from {filepath}")
        return iteration


if __name__ == '__main__':
    # 简单的自博弈训练循环（加强版默认配置）
    trainer = Trainer()
    num_iterations = 3          # 训练轮次从 1 提升到 3
    games_per_iteration = 50    # 每轮自博弈局数从 10 提升到 50

    for it in range(num_iterations):
        print(f"=== Iteration {it + 1}/{num_iterations} self-play ===")
        data = trainer.self_play(num_games=games_per_iteration)

        # 保存训练数据到CSV
        csv_filename = f"iteration_{it + 1}_games_{games_per_iteration}.csv"
        trainer.save_training_data_to_csv(data, csv_filename)

        trainer.train(data)
