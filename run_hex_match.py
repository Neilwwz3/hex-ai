#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hex游戏智能体对战脚本 - 使用自带的Game框架显示实时反馈
运行MCTS Agent vs AlphaBeta Agent
"""

import os
import sys

# 设置控制台编码为UTF-8，解决中文乱码问题
if os.name == 'nt':  # Windows系统
    import io
    # 设置默认编码为UTF-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    # 设置环境变量
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# 添加src目录到Python路径
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

def run_match(player1_cmd, player2_cmd, board_size=11, verbose=False):
    """
    运行一场对战 - 使用自带的Game框架，显示实时反馈
    """
    from Game import Game

    print(f"=== Hex游戏对战 ===")
    print(f"玩家1: {player1_cmd}")
    print(f"玩家2: {player2_cmd}")
    print(f"棋盘大小: {board_size}x{board_size}")
    print(f"详细模式: {'开启' if verbose else '关闭'}")
    print("-" * 60)

    # 创建Game实例
    game = Game(
        board_size=board_size,
        player1={'name': 'MCTS Agent', 'run string': player1_cmd},
        player2={'name': 'AlphaBeta Agent', 'run string': player2_cmd},
        verbose=verbose,
        log=False,
        print_protocol=False,
        kill_bots=True,
        silent_bots=True
    )

    # 运行对战 - 这会显示实时反馈
    game.run()

if __name__ == "__main__":
    # 调用自带的Game框架进行MCTS vs AlphaBeta对战
    run_match(
        "python3 Group114514/run_agent.py",
        "python3 Group114514/AlphaBetaAgent.py",
        board_size=11,
        verbose=True
    )