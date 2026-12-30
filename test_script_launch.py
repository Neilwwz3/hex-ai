#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本启动是否正常
"""

import subprocess
import time
import signal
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

def test_script_launch():
    """测试脚本是否能正常启动并显示初始信息"""
    print("=== 测试脚本启动 ===")

    try:
        # 启动quick_match.py
        process = subprocess.Popen(
            [sys.executable, 'quick_match.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=os.getcwd()
        )

        # 等待5秒让脚本启动并显示初始信息
        time.sleep(5)

        # 检查是否有输出
        if process.poll() is None:
            print("[OK] 脚本成功启动，显示初始信息:")
            # 读取并显示前几行输出
            output, error = process.communicate(timeout=1)
            lines = output.split('\n')[:10]  # 只显示前10行
            for line in lines:
                if line.strip():
                    print(f"  {line}")

            # 终止进程
            process.terminate()
            process.wait(timeout=5)
            print("[OK] 脚本启动测试完成")
        else:
            print(f"[FAIL] 脚本启动失败，退出码: {process.returncode}")
            output, error = process.communicate()
            print(f"输出: {output}")
            print(f"错误: {error}")

    except subprocess.TimeoutExpired:
        print("[OK] 脚本正常运行中，显示实时反馈")
        process.terminate()
        process.wait(timeout=5)
    except Exception as e:
        print(f"[FAIL] 测试异常: {e}")

if __name__ == "__main__":
    test_script_launch()