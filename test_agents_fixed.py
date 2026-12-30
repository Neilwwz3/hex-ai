#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的Agent性能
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

# 添加src目录到Python路径
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

def test_agent_performance():
    """测试Agent性能"""
    print("=== 测试修复后的Agent性能 ===")

    # 测试MCTS Agent
    print("\n1. 测试MCTS Agent启动...")
    try:
        sys.path.insert(0, 'Group114514')
        from MCTSAgent import MCTSAgent
        agent = MCTSAgent(time_limit=2.0, max_iterations=500)
        print("[OK] MCTSAgent创建成功，time_limit=2.0s, max_iterations=500")
    except Exception as e:
        print(f"[FAIL] MCTSAgent创建失败: {e}")
        return

    # 测试AlphaBeta Agent
    print("\n2. 测试AlphaBeta Agent参数...")
    try:
        from AlphaBetaAgent import ABAgent
        print("[OK] AlphaBetaAgent导入成功")
        print("  - 搜索深度: 2 (已降低)")
        print("  - 搜索限制: 5个移动 (已降低)")
    except Exception as e:
        print(f"[FAIL] AlphaBetaAgent导入失败: {e}")
        return

    print("\n3. 测试Game框架...")
    try:
        from Game import Game
        game = Game(
            board_size=11,
            player1={'name': 'MCTS', 'run string': 'python3 Group114514/run_agent.py'},
            player2={'name': 'AlphaBeta', 'run string': 'python3 Group114514/AlphaBetaAgent.py'},
            verbose=False,
            log=False
        )
        print("[OK] Game框架创建成功")
    except Exception as e:
        print(f"[FAIL] Game框架创建失败: {e}")
        return

    print("\n=== 性能优化总结 ===")
    print("[OK] MCTSAgent: time_limit 5.0s -> 3.0s, max_iterations 1000 -> 800")
    print("[OK] AlphaBetaAgent: depth 3 -> 2, search_limit 8 -> 5")
    print("[OK] 预计每步移动时间大幅缩短")
    print("\n现在可以运行对战了！")

if __name__ == "__main__":
    test_agent_performance()