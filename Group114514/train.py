#!/usr/bin/env python3
"""
Hex游戏神经网络训练脚本
支持自博弈数据生成、模型训练、数据保存等功能
"""

import os
import sys
from Trainer import Trainer

def main():
    print("=== Hex游戏神经网络训练脚本 ===")
    print("选择训练模式:")
    print("1. 完整训练循环（自博弈 + 训练）")
    print("2. 只生成训练数据")
    print("3. 只训练现有数据")
    print("4. 加载并继续训练")

    choice = input("请选择模式 (1-4): ").strip()

    if choice == "1":
        # 完整训练循环
        num_iterations = int(input("训练轮数: ") or "5")
        games_per_iter = int(input("每轮自博弈局数: ") or "50")

        # 默认使用更高的 epoch 和 batch_size 进行强化训练
        trainer = Trainer(num_epochs=15, batch_size=64)

        for it in range(num_iterations):
            print(f"\n=== 训练轮次 {it + 1}/{num_iterations} ===")

            # 自博弈生成数据
            print("正在进行自博弈...")
            data = trainer.self_play(num_games=games_per_iter)

            # 保存数据
            csv_name = f"iter_{it+1}_games_{games_per_iter}.csv"
            trainer.save_training_data_to_csv(data, csv_name)

            # 训练模型
            print("正在训练模型...")
            trainer.train(data)

    elif choice == "2":
        # 只生成数据
        games = int(input("生成多少局游戏数据: ") or "50")
        trainer = Trainer()

        print(f"正在生成 {games} 局自博弈数据...")
        data = trainer.self_play(num_games=games)

        csv_name = input("保存文件名 (默认: generated_data.csv): ").strip() or "generated_data.csv"
        trainer.save_training_data_to_csv(data, csv_name)
        print("数据生成完成！")

    elif choice == "3":
        # 只训练现有数据
        csv_file = input("输入要训练的CSV文件名: ").strip()
        if not csv_file:
            print("错误：必须指定CSV文件名")
            return

        # 仅训练现有数据时，适当增加 epoch
        trainer = Trainer(num_epochs=20, batch_size=64)

        print(f"正在加载数据: {csv_file}")
        data = trainer.load_training_data_from_csv(csv_file)

        if data:
            print("开始训练...")
            trainer.train(data)
        else:
            print("加载数据失败")

    elif choice == "4":
        # 加载模型并继续训练
        iteration = int(input("从第几轮模型继续 (0表示最新): ") or "0")
        games = int(input("新增多少局自博弈数据: ") or "20")

        trainer = Trainer()
        if iteration > 0:
            trainer.load_latest_model()  # 加载现有模型

        print("正在生成新的训练数据...")
        new_data = trainer.self_play(num_games=games)

        # 可以选择加载旧数据合并
        merge_old = input("是否合并旧的训练数据? (y/n): ").strip().lower()
        if merge_old == 'y':
            old_csv = input("输入旧数据CSV文件名: ").strip()
            if old_csv:
                old_data = trainer.load_training_data_from_csv(old_csv)
                new_data.extend(old_data)
                print(f"合并了 {len(old_data)} 个旧样本")

        csv_name = f"continued_iter_{iteration+1}_games_{len(new_data)}.csv"
        trainer.save_training_data_to_csv(new_data, csv_name)

        print("继续训练...")
        trainer.train(new_data)

    else:
        print("无效选择")

if __name__ == "__main__":
    main()