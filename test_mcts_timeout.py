#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试MCTS Agent的30秒时间限制
"""

import os
import sys
import time

# 设置控制台编码为UTF-8，解决中文乱码问题
if os.name == 'nt':  # Windows系统
    import io
    # 设置默认编码为UTF-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    # 设置环境变量
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# 添加Group114514目录到Python路径
sys.path.insert(0, 'Group114514')

def test_mcts_timeout():
    """测试MCTS Agent是否在30秒内完成搜索"""
    print("=== 测试MCTS Agent 30秒时间限制 ===")

    try:
        from MCTSAgent import MCTSAgent

        # 创建一个简单的测试局面
        agent = MCTSAgent(
            board_size=11,
            time_limit=30.0,      # 30秒限制
            max_iterations=10000, # 允许更多迭代
            model_path='agents/Group6/models/model_0.pth'
        )

        # 设置一个测试局面（不是空棋盘）
        import numpy as np
        agent.board = np.full((11, 11), '0', dtype=str)
        # 在中间放几个子来创建一个更复杂的局面
        agent.board[5][5] = 'R'
        agent.board[4][5] = 'B'
        agent.board[6][5] = 'R'
        agent.colour = 'B'  # 黑方
        agent.turn_count = 3

        print("开始MCTS搜索 (30秒限制)...")
        start_time = time.time()

        # 执行搜索
        best_move = agent.mcts_search()

        end_time = time.time()
        elapsed = end_time - start_time

        print(".2f")
        print(f"最佳移动: {best_move}")

        if elapsed <= 32.0:  # 允许1-2秒误差
            print("[OK] 时间限制工作正常!")
        else:
            print("[FAIL] 超出时间限制!")

        return True

    except Exception as e:
        print(f"[FAIL] 测试失败: {e}")
        return False

if __name__ == "__main__":
    test_mcts_timeout()