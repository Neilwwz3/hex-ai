#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试中文输出是否正常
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

def test_chinese_output():
    """测试中文输出"""
    print("=== Hex游戏中文输出测试 ===")
    print("棋盘大小: 11x11")
    print("玩家1: MCTS Agent")
    print("玩家2: AlphaBeta Agent")
    print("搜索时间限制: 30秒")
    print("搜索深度: 2层")
    print("搜索移动数: 5个")
    print("✓ 中文输出测试成功！")
    print("现在可以正常显示中文了！")

if __name__ == "__main__":
    test_chinese_output()