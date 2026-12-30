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
        self.depth = 2  # 降低搜索深度以避免超时
        self.neighbour_direction = [(0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1)]
        self.virtual_connection = [(-2, 1), (-1, -1), (-1, 2), (1, -2), (1, 1), (2, -1)]
        self.opening_moves = None
        self.inf_board = None
        self.search_limit = 5  # 进一步降低搜索移动数量以加快速度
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
                        self.my_virtual_connections = {}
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
                for pos in self.my_virtual_connections[o_pos]:
                    if pos == o_pos:
                        # remove
                        self.my_virtual_connections[o_pos].remove(pos)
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
        for pos, v_neighbours in self.my_virtual_connections.items():
            for v_pos in v_neighbours:
                if self.board[v_pos[0]][v_pos[1]] == self.colour:
                    control_zone = self.check_control_zone(pos, v_pos)
                    if control_zone is not None:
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
                # Choose random position from opening moves
                target = random.choice(self.opening_moves)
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
            self.board[move[0]][move[1]] = self.colour
            self.my_moves.append(move)
            move_score = self.alphabeta(self.depth, -self.INFINITY, self.INFINITY, False)
            self.board[move[0]][move[1]] = 0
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
                    scores[i][0] = "0" if self.board[i][0] == self.colour else 1
                if self.board[i][-1] != self.opp_colour(colour):
                    heapq.heappush(queue_reverse, (0, (i, self.board_size - 1)))
                    scores_reverse[i][-1] = "0" if self.board[i][-1] == self.colour else 1
        else:
            for j in range(self.board_size):
                if self.board[0][j] != self.opp_colour(colour):
                    heapq.heappush(queue, (0, (0, j)))
                    scores[0][j] = "0" if self.board[0][j] == self.colour else 1
                if self.board[-1][j] != self.opp_colour(colour):
                    heapq.heappush(queue_reverse, (0, (self.board_size - 1, j)))
                    scores_reverse[-1][j] = "0" if self.board[-1][j] == self.colour else 1

        # main loop of dijkstra
        while queue:
            _, (x, y) = heapq.heappop(queue)
            if (x, y) in visited:
                continue
            visited.add((x, y))
            for nx, ny in self.get_neighbours(x, y):
                if self.board[nx][ny] == self.opp_colour(colour):
                    cost = self.INFINITY
                elif self.board[nx][ny] == self.colour:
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
            for nx, ny in self.get_neighbours(x, y):
                if self.board[nx][ny] == self.opp_colour(colour):
                    cost = self.INFINITY
                elif self.board[nx][ny] == self.colour:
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
        The game is over if there is a path from one side to the other side.
        """
        visited = set()
        if self.colour == "R":
            for i in range(self.board_size):
                if self.board[i][0] == self.colour and self.dfs(i, 0, visited):
                    return True
        else:
            for j in range(self.board_size):
                if self.board[0][j] == self.colour and self.dfs(0, j, visited):
                    return True
        return False

    def dfs(self, x, y, visited):
        """Depth-first search from position (x, y)."""
        if x < 0 or x >= self.board_size or y < 0 or y >= self.board_size or (x, y) in visited or self.board[x][
            y] != self.colour:
            return False
        visited.add((x, y))
        if (self.colour == "R" and y == self.board_size - 1) or (self.colour == "B" and x == self.board_size - 1):
            return True
        for dx, dy in self.neighbour_direction:
            if self.dfs(x + dx, y + dy, visited):
                return True
        return False

    def alphabeta(self, depth, alpha, beta, is_max):
        if depth == 0 or self.game_over():
            return self.evaluate()
        if is_max:
            max_eval = -self.INFINITY
            moves = self.get_moves(self.colour)
            for move in moves:
                if self.board[move[0]][move[1]] != "0":
                    continue
                self.board[move[0]][move[1]] = self.colour
                self.my_moves.append(move)
                eval = self.alphabeta(depth - 1, alpha, beta, False)
                self.board[move[0]][move[1]] = 0
                self.my_moves.pop()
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
                eval = self.alphabeta(depth - 1, alpha, beta, True)
                self.board[move[0]][move[1]] = 0
                self.opp_moves.pop()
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
            if x == 0 or x == self.board_size:
                return self.board[x][y] == "0"
        else:  # colour == "B"
            if y == 0 or y == self.board_size:
                return self.board[x][y] == "0"
        return False

    def get_moves(self, colour):
        """Returns a list of good moves based on weights."""
        chains = self.get_connection_chain()
        if chains:
            for chain in chains:
                for c_pos in [chain[0]] + [chain[-1]]:
                    if (c_pos not in self.tmp) and (not self.is_on_edge(c_pos, colour)):
                        left_neighbours = self.get_neighbours(c_pos[0], c_pos[1])
                        right_neighbours = self.get_neighbours(c_pos[0], c_pos[1])
                        for pos in left_neighbours + right_neighbours:
                            if self.is_on_edge(pos, colour):
                                self.tmp.append(pos)
                                return [pos]
        scores_fow, scores_inv = self.get_dijkstra_scores(colour, separate=True)
        scores = scores_fow + scores_inv
        for o_pos in self.my_virtual_connections:
            for v_pos in self.my_virtual_connections[o_pos]:
                scores[v_pos[0]][v_pos[1]] *= 0.7
        for o_pos in self.opp_virtual_connections:
            for v_pos in self.opp_virtual_connections[o_pos]:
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
        indices = np.argpartition(flattened, self.search_limit)[:self.search_limit]
        two_d_indices = np.unravel_index(indices, scores.shape)
        result = list(zip(*two_d_indices))
        for pos in result:
            if pos in self.my_moves or pos in self.opp_moves:
                result.remove(pos)
        return result

    def get_connection_chain(self):
        chains = []
        visited = set()
        for move in self.my_moves:
            if move not in visited:
                chain = [move]
                chain = self.find_connections(move[0], move[1], chain, visited)
                if len(chain) > 1:
                    # Sort the pieces in the chain
                    if self.colour == "R":
                        chain.sort(key=lambda piece: min(piece[1], self.board_size - 1 - piece[1]))
                    else:  # self.colour == "B"
                        chain.sort(key=lambda piece: min(piece[0], self.board_size - 1 - piece[0]))
                    chains.append(chain)
        # calculate ratio and sort
        chains = sorted(chains, key=lambda chain: len(chain) / self.get_closest_distance(chain), reverse=True)
        return chains

    def find_connections(self, x, y, chain, visited):
        visited.add((x, y))
        for nx, ny in self.get_neighbours(x, y):
            if self.board[nx][ny] == self.colour and (nx, ny) not in visited:
                chain.append((nx, ny))
                visited.add((nx, ny))  # Add piece to visited before recursion
                self.find_connections(nx, ny, chain, visited)
        for pos in self.virtual_connection:
            nx, ny = x + pos[0], y + pos[1]
            if (0 <= nx < self.board_size) and (0 <= ny < self.board_size) and (self.board[nx][ny] == self.colour) and (
                    len(list(set(self.get_neighbours(nx, ny)) & set(self.get_neighbours(x, y)))) > 1) and (
                    nx, ny) not in visited:
                chain.append((nx, ny))
                visited.add((nx, ny))  # Add piece to visited before recursion
                self.find_connections(nx, ny, chain, visited)
        return chain

    def get_closest_distance(self, chain):
        min_distance_to_side1 = self.board_size
        min_distance_to_side2 = self.board_size
        for x, y in chain:
            if self.colour == "R":
                distance_to_side1 = y
                distance_to_side2 = self.board_size - 1 - y
            else:  # self.colour == "B"
                distance_to_side1 = x
                distance_to_side2 = self.board_size - 1 - x
            min_distance_to_side1 = min(min_distance_to_side1, distance_to_side1)
            min_distance_to_side2 = min(min_distance_to_side2, distance_to_side2)
        return min_distance_to_side1 + min_distance_to_side2


if __name__ == "__main__":
    agent = ABAgent()
    agent.run()