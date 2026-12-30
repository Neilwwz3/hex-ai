# 恢复仓库结构并保留新模型代码

## 当前情况简述

- **分支**: `alpha-beta`（跟踪 origin/alpha-beta）
- **被改乱/删除的**: 多个 `agents/DefaultAgents`、`agents/Group6/AlphaBetaAgent.py` 与 `cmd.txt`、部分 TestAgents 等
- **要保留的新代码**: 在 `Group114514/` 下（MCTSAgent、NeuralNetwork、Trainer、run_agent 等）

## 第一步：备份新模型代码（防止误操作丢失）

在**项目目录外**复制一份，例如：

```powershell
# 在 PowerShell 中执行（请先 cd 到你想放备份的目录，例如 .）
Copy-Item -Path "./Group114514" -Destination "./Group114514_backup" -Recurse -Force
```

确认 `./Group114514_backup` 里有 MCTSAgent.py、NeuralNetwork.py、Trainer.py 等再继续。

---

## 第二步：恢复仓库到“干净”状态（不丢未跟踪文件）

在项目根目录执行：

```powershell
cd .

# 只恢复所有「已跟踪」文件的修改/删除，不动未跟踪的 Group114514
git checkout -- .
```

执行后：

- 被删除的 `agents/Group6/AlphaBetaAgent.py`、`cmd.txt` 等会回来
- 被改动的 DefaultAgents、Group888、TestAgents 等会恢复为当前分支最后一次提交的状态
- **不会**删除 `Group114514/`（它是未跟踪的，`checkout -- .` 不会动它）

---

## 第三步（二选一）：如何把新代码“合并”进仓库

### 方案 A：直接保留 Group114514 目录（最简单）

1. 恢复后确认 `Group114514/` 还在。
2. 把需要提交的加入版本控制（建议先加 .gitignore 再 add，避免把 __pycache__、大模型文件等提交进去）：

   ```powershell
   # 若还没有 .gitignore，可先加几行（在项目根目录）
   # 在 .gitignore 里添加：
   # __pycache__/
   # *.pyc
   # *.pth
   # 等

   git add Group114514/
   # 若你希望一并提交其它新文件（如 environment.yml、README 等）：
   # git add environment.yml README.md SETUP_ENVIRONMENT.md
   git status   # 检查一下
   git commit -m "feat: add Group114514 MCTS/neural net agent and training code"
   ```

3. 之后若要推送到远端：`git push origin alpha-beta`（按你们实际分支名来）。

### 方案 B：按“原有文件结构”重构再合并（新代码放进 agents/Group6）

目标：让比赛/评测用的入口仍在 `agents/Group6/`，新模型代码也归到该目录下。

1. **恢复**（第二步）做完后，`agents/Group6/` 里应有原来的 `AlphaBetaAgent.py` 和 `cmd.txt`。

2. **把新代码拷贝到 Group6**（示例，可按你喜好调整子目录）：

   ```powershell
   cd .

   # 拷贝新 agent 与依赖到 Group6
   Copy-Item Group114514\MCTSAgent.py agents\Group6\
   Copy-Item Group114514\NeuralNetwork.py agents\Group6\
   Copy-Item Group114514\AlphaBetaAgent.py agents\Group6\   # 若你要保留新版 AlphaBeta
   Copy-Item Group114514\run_agent.py agents\Group6\       # 若入口用这个
   Copy-Item -Recurse Group114514\agents\Group6\models agents\Group6\   # 模型与数据（如有需要）
   Copy-Item Group114514\requirements.txt agents\Group6\   # 可选
   ```

3. **改 `agents/Group6/cmd.txt`**  
   让评测/启动命令指向新入口，例如用 MCTSAgent 时：

   ```
   python MCTSAgent.py
   ```
   若 MCTSAgent 和 run_agent 的启动方式不同，按你实际用法改（例如 `python run_agent.py`）。

4. **处理 MCTSAgent 里的 import**  
   `MCTSAgent.py` 里有 `from NeuralNetwork import NeuralNetwork`，若 NeuralNetwork.py 已同目录放到 `agents/Group6/`，且用 `python MCTSAgent.py` 在 `agents/Group6/` 下运行，一般不需改。若你改成从别处运行，再按需改 import 或 `sys.path`。

5. **提交**：

   ```powershell
   git add agents/Group6/
   git status
   git commit -m "feat: add MCTS/neural net agent under agents/Group6, keep original structure"
   ```

6. 若不再需要仓库根目录下的 `Group114514/`，可删除或加入 .gitignore；若保留做开发/训练用，可只提交 `agents/Group6/` 的改动，不提交根目录的 `Group114514/`（或按需选择性 add）。

---

## 若你希望“完全按远程重新来一次”（可选）

若你更想以远程为唯一真相，再手动把新代码加回去：

```powershell
cd .
# 1. 备份已完成（第一步）

# 2. 用远程 alpha-beta 覆盖本地（会丢所有未提交的修改！）
git fetch origin
git reset --hard origin/alpha-beta

# 3. 从备份把新代码拷回来
Copy-Item -Path "./Group114514_backup/*" -Destination "./Group114514" -Recurse -Force

# 4. 再按方案 A 或 B 添加、重构、提交
```

---

## 建议顺序总结

1. 备份 `Group114514` 到 `./Group114514_backup`。
2. 在项目里执行 `git checkout -- .` 恢复被改乱/删除的文件。
3. 选方案 A（保留 Group114514 目录）或方案 B（拷贝到 agents/Group6 并改 cmd.txt）。
4. 按需添加 .gitignore → `git add` → `git commit` → 需要时 `git push`。

这样既能恢复原有仓库结构，又不会丢掉新模型相关代码，并能按你选的方式 merge 进当前分支。
