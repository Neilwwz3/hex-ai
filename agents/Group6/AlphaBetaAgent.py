import heapq
import random
import socket

import numpy as np


class ABAgent():
    HOST = "127.0.0.1"
    PORT = 1234
    INFINITY = 100000

    def __init__(self, board_size=11):
        self.s = socket.socket(
            socket.AF_INET, socket.SOCK_STREAM
        )
        self.s.connect((self.HOST, self.PORT))
        self.board_size = board_size
        self.board = None
        self.colour = ""
        self.turn_count = 0
        self.my_moves = []
        self.my_virtual_connections = {}
        self.opp_virtual_connections = {}
        self.opp_moves = []
        self.depth = 3
        self.neighbour_direction = [(0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1)]
        self.virtual_connection = [(-2, 1), (-1, -1), (-1, 2), (1, -2), (1, 1), (2, -1)]
        self.opening_moves = None
        self.inf_board = None
        self.search_limit = 8
        self.penalty_factor = 0.5
        self.tmp = []

    def run(self):
        """Reads data until it receives an END message or the socket closes."""
        while True:
            data = self.s.recv(1024)
            if not data:
                break
            if self.interpret_data(data):
                break

    def interpret_data(self, data):
        """Checks the type of message and responds accordingly. Returns True
        if the game ended, False otherwise.
        """
        messages = data.decode("utf-8").strip().split("\n")
        messages = [x.split(";") for x in messages]
        for s in messages:
            if s[0] == "START":
                self.board_size = int(s[1])
                self.colour = s[2]
                self.board = np.full((self.board_size, self.board_size), '0')
                self.opening_moves = self.get_virtual_neighbours(self.board_size // 2, self.board_size // 2)
                self.inf_board = np.full((self.board_size, self.board_size), self.INFINITY, dtype=float)

                if self.colour == "R":
                    self.make_move()
            elif s[0] == "END":
                return True
            elif s[0] == "CHANGE":
                if s[3] == "END":
                    return True
                elif s[1] == "SWAP":
                    self.colour = self.opp_colour()
                    if s[3] == self.colour:
                        self.opp_moves = [self.my_moves[0]]
                        self.my_moves = []
                        # 交换颜色后，之前基于旧视角的虚连缓存全部失效
                        self.my_virtual_connections = {}
                        self.opp_virtual_connections = {}
                        self.make_move()
                elif s[3] == self.colour:
                    action = [int(x) for x in s[1].split(",")]
                    self.board[action[0]][action[1]] = self.opp_colour()
                    self.opp_moves.append((action[0], action[1]))
                    self.update_virtual_connections(action, self.opp_colour())
                    self.make_move()

        return False

    def update_virtual_connections(self, pos, colour=None):
        colour = self.colour if colour is None else colour
        if colour == self.colour:
            self.my_virtual_connections[(pos[0], pos[1])] = self.get_virtual_neighbours(pos[0], pos[1])
            for o_pos in self.my_virtual_connections:
                for v_pos in list(self.my_virtual_connections[o_pos]):
                    if v_pos == o_pos:
                        # remove self-loop virtual connections
                        self.my_virtual_connections[o_pos].remove(v_pos)
        else:
            self.opp_virtual_connections[(pos[0], pos[1])] = self.get_virtual_neighbours(pos[0], pos[1])

    def get_neighbours_new(self, x, y):
        neighbours = []
        for pos in self.neighbour_direction:
            nx, ny = x + pos[0], y + pos[1]
            if (0 <= nx < self.board_size) and (0 <= ny < self.board_size):
                neighbours.append((nx, ny))
        return neighbours

    def check_control_zone(self, origin_pos, virtual_pos):
        o_neighbours = set(self.get_neighbours_new(origin_pos[0], origin_pos[1]))
        v_neighbours = set(self.get_neighbours_new(virtual_pos[0], virtual_pos[1]))
        intersection = list(o_neighbours & v_neighbours)
        if len(intersection) == 2:
            # one position occupied by opponent
            if self.board[intersection[0][0]][intersection[0][1]] == "0" and self.board[intersection[1][0]][
                intersection[1][1]] == self.opp_colour():
                return intersection[0]
            elif self.board[intersection[0][0]][intersection[0][1]] == self.opp_colour() and \
                    self.board[intersection[1][0]][intersection[1][1]] == "0":
                return intersection[1]
        return None

    def check_virtual_connection(self):
        """Check opponent virtual connections and return a blocking move if any.

        We look at the opponent's virtual connections and try to place a stone
        in their control zone to prevent them from forming a strong connection.
        """
        for pos, v_neighbours in self.opp_virtual_connections.items():
            for v_pos in v_neighbours:
                # v_pos 是通过 get_virtual_neighbours 得到的“虚连接”位置，本身保证是空位。
                # 防守逻辑只需要根据 (origin_pos, virtual_pos) 计算控制区的落子点，无需再检查 v_pos 上已有棋子。
                control_zone = self.check_control_zone(pos, v_pos)
                if control_zone is not None and self.board[control_zone[0]][control_zone[1]] == "0":
                    return control_zone
        return None

    def execute_move(self, move):
        self.s.sendall(bytes(f"{move[0]},{move[1]}\n", "utf-8"))
        self.board[move[0]][move[1]] = self.colour
        self.my_moves.append(move)
        self.update_virtual_connections(move)
        self.turn_count += 1

    def make_move(self):
        print(f"{self.colour} making move")
        print(f"move count: {self.turn_count}")
        if not self.my_moves:
            if self.colour == "R":
                # Choose random position from opening moves; if none, fall back to centre
                if self.opening_moves:
                    target = random.choice(self.opening_moves)
                else:
                    target = (self.board_size // 2, self.board_size // 2)
            elif self.board[self.board_size // 2][self.board_size // 2] == "0":
                target = (self.board_size // 2, self.board_size // 2)
            else:
                self.s.sendall(bytes("SWAP\n", "utf-8"))
                return
            self.execute_move(target)
            return
        virtual_connect_defense = self.check_virtual_connection()
        if virtual_connect_defense is not None:
            print(f"Defense: {virtual_connect_defense}")
            self.execute_move(virtual_connect_defense)
            return
        best_score = -self.INFINITY
        moves = self.get_moves(self.colour)
        # 如果启发式返回为空列表，退化为在棋盘上任选一个合法空位
        if not moves:
            fallback_moves = [
                (i, j)
                for i in range(self.board_size)
                for j in range(self.board_size)
                if self.board[i][j] == "0"
            ]
            if fallback_moves:
                self.execute_move(random.choice(fallback_moves))
            return
        if len(moves) == 1:
            self.execute_move(moves[0])
            return
        total_moves = len(moves)
        count = 0
        best_move = moves[0]
        print(f"total moves: {moves}")
        for move in moves:
            count += 1
            print(f"{count}/{total_moves}")
            if self.board[move[0]][move[1]] != "0":
                continue
            # 搜索树中始终用字符串 '0' 表示空位，避免与初始化的类型不一致
            self.board[move[0]][move[1]] = self.colour
            self.my_moves.append(move)
            move_score = self.alphabeta(self.depth, -self.INFINITY, self.INFINITY, False)
            self.board[move[0]][move[1]] = "0"
            self.my_moves.pop()
            if move_score > best_score:
                best_score = move_score
                best_move = move
        print(f"best score: {best_score}")
        print(f"best move: {best_move}")
        self.execute_move(best_move)

    def get_dijkstra_scores(self, colour, separate=False):
        scores = self.inf_board.copy()
        scores_reverse = self.inf_board.copy()
        queue = []
        queue_reverse = []
        visited = set()
        visited_reverse = set()

        # initialize the scores
        if colour == "B":
            for i in range(self.board_size):
                if self.board[i][0] != self.opp_colour(colour):
                    heapq.heappush(queue, (0, (i, 0)))
                    # scores 使用浮点数，与 inf_board 的 dtype 保持一致；对 colour 方的棋赋 0 成本
                    scores[i][0] = 0.0 if self.board[i][0] == colour else 1.0
                if self.board[i][-1] != self.opp_colour(colour):
                    heapq.heappush(queue_reverse, (0, (i, self.board_size - 1)))
                    scores_reverse[i][-1] = 0.0 if self.board[i][-1] == colour else 1.0
        else:
            for j in range(self.board_size):
                if self.board[0][j] != self.opp_colour(colour):
                    heapq.heappush(queue, (0, (0, j)))
                    scores[0][j] = 0.0 if self.board[0][j] == colour else 1.0
                if self.board[-1][j] != self.opp_colour(colour):
                    heapq.heappush(queue_reverse, (0, (self.board_size - 1, j)))
                    scores_reverse[-1][j] = 0.0 if self.board[-1][j] == colour else 1.0

        # main loop of dijkstra
        while queue:
            _, (x, y) = heapq.heappop(queue)
            if (x, y) in visited:
                continue
            visited.add((x, y))
            # 在 Dijkstra 中，我们需要遍历所有六邻域，而不仅仅是空格
            for dx, dy in self.neighbour_direction:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.board_size and 0 <= ny < self.board_size):
                    continue
                if self.board[nx][ny] == self.opp_colour(colour):
                    cost = self.INFINITY
                elif self.board[nx][ny] == colour:
                    cost = 0
                else:
                    cost = 1
                if scores[nx][ny] > scores[x][y] + cost:
                    scores[nx][ny] = scores[x][y] + cost
                    heapq.heappush(queue, (scores[nx][ny], (nx, ny)))

        # reverse dijkstra
        while queue_reverse:
            _, (x, y) = heapq.heappop(queue_reverse)
            if (x, y) in visited_reverse:
                continue
            visited_reverse.add((x, y))
            for dx, dy in self.neighbour_direction:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.board_size and 0 <= ny < self.board_size):
                    continue
                if self.board[nx][ny] == self.opp_colour(colour):
                    cost = self.INFINITY
                elif self.board[nx][ny] == colour:
                    cost = 0
                else:
                    cost = 1
                if scores_reverse[nx][ny] > scores_reverse[x][y] + cost:
                    scores_reverse[nx][ny] = scores_reverse[x][y] + cost
                    heapq.heappush(queue_reverse, (scores_reverse[nx][ny], (nx, ny)))
        if separate:
            return scores, scores_reverse
        else:
            # combine the scores, the sum of each node
            scores = scores + scores_reverse - 1
            return scores

    def sum_matrix(self, matrix, n=200):
        total_sum = 0
        for row in matrix:
            for element in row:
                if element <= n:
                    total_sum += element
        return total_sum

    def penalized_sum(self, matrix):
        flattened_matrix = matrix.flatten()
        # remove all elements that are greater than 200
        flattened_matrix = flattened_matrix[flattened_matrix < 200]
        # calculate the sum of the matrix
        total_sum = np.sum(flattened_matrix)
        # calculate the standard deviation of the matrix
        std_dev = np.std(flattened_matrix)
        penalty = std_dev * self.penalty_factor
        penalized_total = total_sum - penalty
        return penalized_total

    def evaluate(self):
        """
        Evaluate the current board. The weight is higher in the position that is closer to the sides.
        Evaluation based on distance to border.
        Score computed by taking difference of dijkstra score of opponent and current player
        """
        my = self.get_dijkstra_scores(self.colour)
        opp = self.get_dijkstra_scores(self.opp_colour())
        opp_shortest = self.sum_matrix(opp)
        score = opp_shortest - self.sum_matrix(my)
        return score

    def game_over(self):
        """Check if the game is over.
        The game is over if either player has formed a connecting path.
        """
        return self._has_won(self.colour) or self._has_won(self.opp_colour())

    def _has_won(self, player):
        """Return True if the given player has a connecting path."""
        visited = set()
        if player == "R":
            for i in range(self.board_size):
                if self.board[i][0] == player and self._dfs_colour(i, 0, visited, player):
                    return True
        else:  # player == "B"
            for j in range(self.board_size):
                if self.board[0][j] == player and self._dfs_colour(0, j, visited, player):
                    return True
        return False

    def _dfs_colour(self, x, y, visited, player):
        """Depth-first search from position (x, y) for a specific player."""
        if (
            x < 0
            or x >= self.board_size
            or y < 0
            or y >= self.board_size
            or (x, y) in visited
            or self.board[x][y] != player
        ):
            return False
        visited.add((x, y))
        if (player == "R" and y == self.board_size - 1) or (player == "B" and x == self.board_size - 1):
            return True
        for dx, dy in self.neighbour_direction:
            if self._dfs_colour(x + dx, y + dy, visited, player):
                return True
        return False

    def alphabeta(self, depth, alpha, beta, is_max):
        if depth == 0 or self.game_over():
            return self.evaluate()

        # 备份虚连状态，避免搜索过程中污染实际局面或其他分支
        orig_my_virtual = {k: list(v) for k, v in self.my_virtual_connections.items()}
        orig_opp_virtual = {k: list(v) for k, v in self.opp_virtual_connections.items()}

        if is_max:
            max_eval = -self.INFINITY
            moves = self.get_moves(self.colour)
            for move in moves:
                if self.board[move[0]][move[1]] != "0":
                    continue
                self.board[move[0]][move[1]] = self.colour
                self.my_moves.append(move)
                # 同步更新虚拟连接，用于后续启发式
                self.update_virtual_connections(move, self.colour)
                eval = self.alphabeta(depth - 1, alpha, beta, False)
                self.board[move[0]][move[1]] = "0"
                self.my_moves.pop()
                # 还原虚连缓存，保证每个分支独立
                self.my_virtual_connections = {k: list(v) for k, v in orig_my_virtual.items()}
                self.opp_virtual_connections = {k: list(v) for k, v in orig_opp_virtual.items()}

                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = self.INFINITY
            moves = self.get_moves(self.opp_colour())
            for move in moves:
                if self.board[move[0]][move[1]] != "0":
                    continue
                self.board[move[0]][move[1]] = self.opp_colour()
                self.opp_moves.append(move)
                # 从对手视角更新虚连
                self.update_virtual_connections(move, self.opp_colour())
                eval = self.alphabeta(depth - 1, alpha, beta, True)
                self.board[move[0]][move[1]] = "0"
                self.opp_moves.pop()
                # 还原虚连缓存
                self.my_virtual_connections = {k: list(v) for k, v in orig_my_virtual.items()}
                self.opp_virtual_connections = {k: list(v) for k, v in orig_opp_virtual.items()}

                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def get_neighbours(self, x, y):
        """Returns a list of neighbours of the given position."""
        neighbours = []
        for pos in self.neighbour_direction:
            nx, ny = x + pos[0], y + pos[1]
            if (0 <= nx < self.board_size) and (0 <= ny < self.board_size) and (self.board[nx][ny] == '0'):
                neighbours.append((nx, ny))
        return neighbours

    def get_virtual_neighbours(self, x, y):
        """Returns a list of virtual neighbours of the given position."""
        virtual_neighbours = []
        for pos in self.virtual_connection:
            nx, ny = x + pos[0], y + pos[1]
            if (0 <= nx < self.board_size) and (0 <= ny < self.board_size) and (self.board[nx][ny] == "0") and (
                    len(list(set(self.get_neighbours(nx, ny)) & set(self.get_neighbours(x, y)))) > 1):
                virtual_neighbours.append((nx, ny))
        return virtual_neighbours

    def opp_colour(self, colour=None):
        """Returns the char representation of the colour opposite to the
        current one.
        """
        colour = self.colour if colour is None else colour
        if colour == "R":
            return "B"
        elif colour == "B":
            return "R"
        else:
            return "None"

    def is_on_edge(self, point, colour):
        """Check is the given point is on the edge of the board."""
        x, y = point
        if colour == "R":
            if x == 0 or x == self.board_size - 1:
                return self.board[x][y] == "0"
        else:  # colour == "B"
            if y == 0 or y == self.board_size - 1:
                return self.board[x][y] == "0"
        return False

    def get_moves(self, colour):
        """Returns a list of good moves based on weights."""
        # 每次重置临时缓存，避免不同局面之间相互污染
        self.tmp = []

        chains = self.get_connection_chain(colour)
        if chains:
            for chain in chains:
                for c_pos in [chain[0]] + [chain[-1]]:
                    if (c_pos not in self.tmp) and (not self.is_on_edge(c_pos, colour)):
                        neighbours = self.get_neighbours(c_pos[0], c_pos[1])
                        for pos in neighbours:
                            if self.is_on_edge(pos, colour):
                                self.tmp.append(pos)
                                return [pos]
        scores_fow, scores_inv = self.get_dijkstra_scores(colour, separate=True)
        scores = scores_fow + scores_inv
        # 根据传入的 colour 视角切换“己方”和“对手”的虚连集合
        if colour == self.colour:
            ally_virtual = self.my_virtual_connections
            enemy_virtual = self.opp_virtual_connections
        else:
            ally_virtual = self.opp_virtual_connections
            enemy_virtual = self.my_virtual_connections
        for o_pos in ally_virtual:
            for v_pos in ally_virtual[o_pos]:
                scores[v_pos[0]][v_pos[1]] *= 0.7
        for o_pos in enemy_virtual:
            for v_pos in enemy_virtual[o_pos]:
                scores[v_pos[0]][v_pos[1]] *= 0.8
        if chains:
            for chain in chains:
                # for pos in chain:
                #     v_neighbours = self.get_virtual_neighbours(pos[0], pos[1])
                #     for v_pos in v_neighbours:
                #         scores[v_pos[0]][v_pos[1]] *= 0.7
                for pos in self.get_neighbours(chain[0][0], chain[0][1]) + self.get_neighbours(chain[-1][0],
                                                                                               chain[-1][1]):
                    scores[pos[0]][pos[1]] *= 0.6
        flattened = scores.flatten()
        n = flattened.size
        if n == 0:
            return []
        # 选择评分最高的若干个位置（而不是最低的）
        count = min(self.search_limit, n)
        # 先用 argpartition 找到前 count 个最大值的大致位置
        # 等价于按 (n - count) 作为分割点，取右侧 count 个
        kth = max(0, n - count)
        indices = np.argpartition(flattened, kth)[kth:]
        # 再在这些候选中按得分从高到低精确排序
        indices = indices[np.argsort(flattened[indices])[::-1]]
        two_d_indices = np.unravel_index(indices, scores.shape)
        # 先生成候选，再一次性过滤掉已有棋子，避免在遍历时修改列表
        result = [
            pos
            for pos in zip(*two_d_indices)
            if (pos not in self.my_moves) and (pos not in self.opp_moves)
        ]
        return result

    def get_connection_chain(self, colour):
        chains = []
        visited = set()
        moves = self.my_moves if colour == self.colour else self.opp_moves
        for move in moves:
            if move not in visited:
                chain = [move]
                chain = self.find_connections(move[0], move[1], chain, visited, colour)
                if len(chain) > 1:
                    # Sort the pieces in the chain
                    if colour == "R":
                        chain.sort(key=lambda piece: min(piece[1], self.board_size - 1 - piece[1]))
                    else:  # colour == "B"
                        chain.sort(key=lambda piece: min(piece[0], self.board_size - 1 - piece[0]))
                    chains.append(chain)
        # calculate ratio and sort，避免除以 0
        chains = sorted(
            chains,
            key=lambda chain: len(chain) / max(1, self.get_closest_distance(chain, colour)),
            reverse=True,
        )
        return chains

    def find_connections(self, x, y, chain, visited, colour):
        visited.add((x, y))
        # 对链路探测来说，需要查看所有邻居，而不仅是空位
        for nx, ny in self.get_neighbours_new(x, y):
            if self.board[nx][ny] == colour and (nx, ny) not in visited:
                chain.append((nx, ny))
                visited.add((nx, ny))  # Add piece to visited before recursion
                self.find_connections(nx, ny, chain, visited, colour)
        for pos in self.virtual_connection:
            nx, ny = x + pos[0], y + pos[1]
            if (0 <= nx < self.board_size) and (0 <= ny < self.board_size) and (self.board[nx][ny] == colour) and (
                    len(list(set(self.get_neighbours(nx, ny)) & set(self.get_neighbours(x, y)))) > 1) and (
                    nx, ny) not in visited:
                chain.append((nx, ny))
                visited.add((nx, ny))  # Add piece to visited before recursion
                self.find_connections(nx, ny, chain, visited, colour)
        return chain

    def get_closest_distance(self, chain, colour):
        min_distance_to_side1 = self.board_size
        min_distance_to_side2 = self.board_size
        for x, y in chain:
            if colour == "R":
                distance_to_side1 = y
                distance_to_side2 = self.board_size - 1 - y
            else:  # colour == "B"
                distance_to_side1 = x
                distance_to_side2 = self.board_size - 1 - x
            min_distance_to_side1 = min(min_distance_to_side1, distance_to_side1)
            min_distance_to_side2 = min(min_distance_to_side2, distance_to_side2)
        return min_distance_to_side1 + min_distance_to_side2


if __name__ == "__main__":
    agent = ABAgent()
    agent.run()
