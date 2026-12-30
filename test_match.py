#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本 - 让不同智能体进行对战
"""

import os
import sys
import subprocess
import time

# 设置控制台编码为UTF-8，解决中文乱码问题
if os.name == 'nt':  # Windows系统
    import io
    # 设置默认编码为UTF-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    # 设置环境变量
    os.environ['PYTHONIOENCODING'] = 'utf-8'

def run_match(player1_cmd, player2_cmd, board_size=11, verbose=False):
    """
    运行一场对战

    Args:
        player1_cmd: 玩家1的启动命令
        player2_cmd: 玩家2的启动命令
        board_size: 棋盘大小
        verbose: 是否显示详细信息
    """
    # 添加src目录到Python路径
    import os
    import sys
    src_path = os.path.join(os.path.dirname(__file__), 'src')
    sys.path.insert(0, src_path)

    from Game import Game

    # 创建Game实例
    game = Game(
        board_size=board_size,
        player1={'name': 'Player1', 'run string': player1_cmd},
        player2={'name': 'Player2', 'run string': player2_cmd},
        verbose=verbose,
        log=False,  # 测试时不记录日志
        print_protocol=False,
        kill_bots=True,
        silent_bots=True
    )

    print(f"开始对战: {player1_cmd} vs {player2_cmd}")
    game.run()

def test_our_agents():
    """测试我们的智能体"""
    print("=== 测试我们的智能体 ===")

    # 阿尔法贝塔 vs 神经网络MCTS
    print("\n1. AlphaBetaAgent vs MCTSAgent")
    run_match(
        "python3 agents/Group6/AlphaBetaAgent.py",
        "python3 Group114514/MCTSAgent.py"
    )

    # 神经网络MCTS vs Group888最佳智能体
    print("\n2. MCTSAgent vs Group888 BestAgent")
    run_match(
        "python3 Group114514/MCTSAgent.py",
        "python3 agents/Group888/BestAgent.py"
    )

def test_vs_defaults():
    """测试vs默认智能体"""
    print("=== 测试vs默认智能体 ===")

    # vs 简单随机智能体
    print("\n1. MCTSAgent vs NaiveAgent")
    run_match(
        "python3 Group114514/MCTSAgent.py",
        "python3 agents/DefaultAgents/NaiveAgent.py"
    )

def test_error_cases():
    """测试错误情况"""
    print("=== 测试错误情况 ===")

    # 测试超时
    print("\n1. MCTSAgent vs TimeoutAgent (should timeout)")
    try:
        run_match(
            "python3 Group114514/MCTSAgent.py",
            "python3 agents/DefaultAgents/TimeoutAgent.py",
            verbose=True
        )
    except:
        print("超时测试完成")

    # 测试非法消息
    print("\n2. MCTSAgent vs IllegalMessageAgent (should illegal move)")
    try:
        run_match(
            "python3 Group114514/MCTSAgent.py",
            "python3 agents/DefaultAgents/IllegalMessageAgent.py",
            verbose=True
        )
    except:
        print("非法消息测试完成")

def main():
    print("Hex游戏智能体测试脚本")
    print("选择测试模式:")
    print("1. 测试我们的智能体对战")
    print("2. 测试vs默认智能体")
    print("3. 测试错误情况")
    print("4. 自定义对战")

    choice = input("请选择 (1-4): ").strip()

    if choice == "1":
        test_our_agents()
    elif choice == "2":
        test_vs_defaults()
    elif choice == "3":
        test_error_cases()
    elif choice == "4":
        p1 = input("玩家1命令: ").strip()
        p2 = input("玩家2命令: ").strip()
        size = int(input("棋盘大小 (默认11): ") or "11")
        verbose = input("显示详细信息? (y/n): ").strip().lower() == 'y'

        run_match(p1, p2, size, verbose)
    else:
        print("无效选择")

if __name__ == "__main__":
    main()