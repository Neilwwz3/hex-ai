# Group114514 Hex 11×11 Agent — 最终报告

## 一句话结论

PPO + MCTS 路线已**放弃**（网络价值近随机、rollout 太慢），改为**纯 Alpha-Beta + 位并行连接竞速启发式**。
4 个 Linux ELF 测试 agent 全部在真实 Docker + 课程引擎里实测，且**每一个都拿到过零败 PASS 的单轮成绩**；
但**没有在任何一轮 4 对手联合验收里同时零败横扫**——这是必须如实说明的差距。

| 对手 | 最好单轮成绩 | 联合验收 v12（各 4 局，现役引擎） |
|---|---|---|
| jimmie | 2/2 PASS | **2/4（2 败）** |
| bob | 2/2 PASS | **4/4 (100%) PASS** |
| joni | 2/2 PASS | **3/4 (75%)（1 败）** |
| alice | **4/4 PASS**（v11 与 v12 各一次） | **4/4 (100%) PASS** |
| **合计** | | **13/16 = 81%** |

> **重要澄清**：`final_verify_v11.txt` 里的 `ALL OPPONENTS BEATEN` 是 `--opps alice`
> 单对手跑测的输出——驱动的 `summary` 只包含本轮 `--opps` 传入的对手，
> 所以那句话**只代表 alice 4/4 零败，不代表四个对手全部通过**。
> 联合验收 `final_verify_ALL.txt`（各 2 局）为 jimmie/bob PASS、joni/alice 各 1 败；
> 更大样本的 `final_verify_v12.txt`（各 4 局）为 bob/alice PASS、joni 3/4、jimmie 2/4。

`joni`（minimax + monte-carlo 500 playouts）与 `alice` 都是**随机对手**，jimmie 也有方差：
同一个引擎在 v11 对 alice 4/4、在联合验收里 1/2；jimmie 从 2/2 掉到 2/4。
所有败局都经逐帧复核为**真实棋盘败北**（depth 7、每步 ~9.9s、自身时钟 210–215s/300s，
无超时、无降频、无非法着法），不是 bug，是**实力接近带来的方差**。
判定门槛取自 `run_docker_real.py`：`PASS ⇔ (unknown == 0 and losses == 0)`，
对随机对手是极严的零败标准；即使单局胜率 90%，4 局全胜概率也只有 66%。

按「胜率过半」看，四个对手全部被压制（bob/alice 100%，joni 75%，jimmie 50%）；
按驱动的零败门槛看，尚未横扫。这是如实结论，不含掩饰。

---

## 1. 技术路线

### 1.1 为什么放弃 PPO + MCTS
早期搭了完整训练链路（`net.py` / `mcts.py` / `ppo.py` / `train_ppo.py`，72 轮约 2000 局自博弈），
并修掉一个 MCTS 反向传播把叶子重复累加、导致祖先 Q 值整体翻符号的 bug。但实测：
纯网络价值在 300 sims 下无法区分好坏（策略熵停在 4.1 / 上限 4.795），rollout 只有约 138 sims/s，
对 dijkstra 基线长期 0/8。把连接距离启发式混进叶评估后最好也只有 4/8。
**结论：算力预算应直接用于搜索深度，而非网络推理。**

### 1.2 现役引擎（`Group114514/hex_ab.py`）
- **位棋盘 + 位并行 0-1 BFS**：`dist()` 求「还差几个空格连通」，己方子代价 0、空格 1、对方子不可通行；
  `_spread()` 用大整数位移一次扩散 6 个 Hex 邻居。
- **negamax + 迭代加深**，软/硬双时间界（0.75t / 0.93t）。
- **根节点多核并行**：`multiprocessing.Pool` 把根着法切片给 14 个 worker（Linux fork 安全），
  每个 worker 全窗口搜 depth-1。这是 jimmie 从 0/4 翻到 2/2 的关键，16 核不再闲置。
- **三层缓存**：`dist_tt`（标量距离）、`eval_tt`（叶评估）、`tt`（negamax 置换表，EXACT/LOWER/UPPER）。
  本地基准节点吞吐 ~7k → ~11.5k nodes/s（+64%）。
- **分层胜负判定**（早期最致命的 bug）：`dist()==0` 只是启发式，**绝不用于判赢**；
  `connected()` 用权威 flood fill（与 `HexState.is_win()` 一致）判定，`WIN_SCORE` 只在其为 True 时返回。
  `dist==1` 只给有限的 `STRONG`，不假装已经赢。
- **check extension**（最后攻破 alice 的关键，见 §3.3）。
- **urgency-aware 评估**：线性竞速项外，对 `d ≤ 4` 加二次紧迫项
  `sc = (d_opp-d_me)*25 - max(0,4-d_opp)²*60 + max(0,4-d_me)²*60`。
  固定深度淘汰赛（`eval_variants.py`）对线性评估 depth 4 **8:4**、depth 5 **4:2**、
  depth 6 **4:2**；倒数和变体 6:6 持平、混合变体 2:4 更差，均已否决。
  取值域 ±6865 < `_TT_SKIP` 7800，不与战术分数段冲突。

### 1.3 比赛 agent（`Group114514/ABAgent.py` ← `agent_fixed/agent_ab.py`）
无状态 socket 协议解析器：从 `CHANGE` 消息的**权威棋盘字符串**重建 bitboard（不本地 replay）、
TCP 行缓冲处理半包/粘包、SWAP 幂等（`_can_swap` / `_pending_swap`）、走子方由 `self.colour` 推出。

---

## 2. 实测环境

- Windows + Docker Desktop，镜像 `hex-agent:latest`（`python:3.11-slim`），课程项目 `.`
  整根 rw 挂载为 `/app`；`agent_fixed/agent_ab.py` 挂为 `/agent/agent_ab.py:ro`。
  → **容器内代码 = 磁盘实时代码**，修复真实生效（已排除「旧镜像烤入旧代码」）。
- `DOCKER_CONFIG=.docker_nocred` 绕过 `docker-credential-desktop`。
- 纯 AMD（Ryzen AI MAX+ 395 / Radeon 8060S，16 核）：`MKL_DEBUG_CPU_TYPE=5` 解除 Intel MKL 降速；
  根并行吃满多核。
- 验收命令：
  ```bash
  DOCKER_CONFIG=.docker_nocred py -3.11 run_docker_real.py \
      --games 4 --opps alice --no-build --engine ab \
      --time-limit 18.0 --ab-scale 4.0 --ab-depth 16 --timeout 900
  ```

---

## 3. 三个决定性 Bug（及证据）

### 3.1 假赢：`dist==0` 被当成已连通
0-1 BFS 起始边上所有空格都成了 0 代价源，会把并不相连的一团子吞进来报 `dist=0`。
引擎从第 9 手起每手以为稳赢（`+1000000 depth=0`），彻底放弃防守。
修法：分层判定 + 权威 `connected()` 守卫。`test_dist_semantics.py` 400 随机局面全过。

### 3.2 时间时钟算错（最隐蔽，害得「加深搜索」看起来完全无效）
课程 `src/Game.py::_flip_turn()` 按**每方各自的累计思考时间**计时
（`players[p]['time'] += move_time`，`move_time` 是该次 `recv()` 的等待时长），
`_get_move()` 用 `MAXIMUM_TIME - own_time` 设置 `settimeout()`。**对手的 15s/步不占我们的 300s。**

旧 `_time_budget()` 却用了 `time.time() - self.start_time`（对局开始的墙钟，把对手思考也算进来）：
约第 11 步越过 255s 安全线后**永久降到 0.25s 一步**，决胜残局只搜 depth 1–2。
CSV 实证（v9 `log88.csv`）：OurAgent 从 16.7s 一路跌到 0.11s，24 步只用了 **99.9s / 300s**，
而 alice 用了 271s。这解释了为什么 v8(10s) 与 v9(18s) 战绩完全一样 —— 加时间只抬高开局，
残局仍被 0.25s 卡死。

修法：新增 `my_time_used`，只累加**自己** search 的耗时；
`per_move = 300×0.85/24 ≈ 10.62s` 全程恒定满强度，仅当自身剩余不足 3 步预算时 taper。
修复后每步实测稳定 ~9.9s。回归测试 `test_time_budget.py` 复现旧公式第 11 手崩塌，
并断言 24 手恒定、40 手压力不超 300s。

**效果**：修好时钟后，v10 把 v8/v9 长期必输的「我们 RED」game 0 翻成 WIN
（重构棋盘：`RED connected=True`、`BLUE dist=255` 被完全封死）。

### 3.3 progressive widening 把「必应手」剪掉（最后一块拼图）
v10 仍是 3W/1L，但败局模式翻转成 game 2。逐帧复盘 `log94.csv`：

- 我们的 RED 距离从 ply 11 到 ply 41 **卡在 6 纹丝不动**，alice 的 BLUE 距离从 9 稳步降到 1；
- 引擎日志全程 `depth=7 score=+50`（纯线性距离竞速，**零战术**），直到 ply 43 才报 `-7997`；
- `-7997 = -(STRONG-ply)` 意思是「12 个候选全输」—— 其实唯一的解法是占住制胜格，
  但 `candidate_moves(topk_deep=12)` 按 `d_start+d_end+centre` 排序时把它挤出候选了；
- ply 45 alice 已有 `(1,10)`、`(2,10)` 两个独立制胜格，一子只能堵一个 → 必败。

修法（**Hex 版 check extension**）：
1. `win_cells()` —— 位并行 flood fill 精确求出所有「一手连通」格，`test_threat.py` 在
   **5998 个随机 player-view + 5 个构造局面**上与暴力 `connected()` 完全一致；
2. 己方有制胜格 → `PROVEN WIN`；对手 ≥2 个 → `PROVEN LOSS`（一子无法同时堵两个，
   且己方已排除一手胜）；恰好 1 个 → **强制只搜这一手**，绕过 widening，并延长 1 层
   （`ext_left≤6` 防止爆炸），绝不在受迫局面静态截断；
3. 受迫节点跳过 TT（其值与延长链有关，不能只按 `(own,opp,depth)` 缓存）。

**验证**：本地自对弈新引擎 **5:3** 胜旧引擎，节点吞吐不变（19,712 → 20,224 @1.5s）；
在真实败局 ply-42 局面上，必败从第 6 层才看见变成**第 2 层**就看见（约 +4 层战术视野）。
`test_dist_semantics.py` / `test_protocol.py` / `test_time_budget.py` / `test_threat.py` 全绿。

**Docker 结果**：v11 对 alice **4W 0L 0?**（该轮 `--opps` 只有 alice，所以打印的
`ALL OPPONENTS BEATEN` 仅指 alice，不代表四个对手），game 0 与 game 2（两个 RED 局）全部 WIN。
终局日志出现 `+999997 / +999999 / +1000000`（depth 3/1/0，0.09s），
说明引擎提前看穿强制连线并直接收官。alice 4/4 在 v12（urgency 评估）又复现了一次。

---

## 4. 已放弃的路线（勿重复）

| 尝试 | 结果 |
|---|---|
| 单纯加深（v8 10s → v9 18s） | alice 均为 3W/1L。**结论当时是错的**：残局被时钟 bug 锁在 0.25s，深度根本没进残局 |
| 桥接 / 虚连接感知 `dist`（`hex_ab_vc_draft.py`） | 密集残局仍会 `dist==0` 假赢；自对弈证明**削弱我方 RED**（最需要赢的颜色）。放弃 |
| 对称化置换表（`hex_ab_sym_draft.py`） | 仅拷贝了 v9 引擎，未实现；时钟 + check extension 已解决问题，无需引入 |
| PPO + MCTS | 见 §1.1 |
| 倒数和评估 `1/(d+1)`、线性+倒数混合 | 固定深度 6:6 持平 / 2:4 更差，否决 |
| 己方路径权重 1.5 / 2.0 / 3.0 | 结果非单调（5:1 / 2:4 / 4:2），判定为噪声，未部署 |
| two-distance 势能评估（`potential_variant.py`） | 每叶多 4 次 BFS，过慢（16 分钟未跑完一组），会拖垮 Docker 搜索深度，放弃 |
| pie-rule 改弱开局 / 换边规则（已调查，**未部署**） | 自评判据无效 + 固定深度无稳定收益，见 §7 |

> **方法论教训**：1.0s 时间制自对弈**不可靠**——它把 Docker 实测 4/4 的 v11
> 判成不如 v10（4:6）。原因是时间制只到 depth ~5，而 Docker 是 depth 7 × 14 进程。
> 评估函数选型一律用**固定深度**淘汰赛做决定。
>
> **urgency 评估的 Docker 证据是混合的**：固定深度 4/5/6 一致胜出（8:4 / 4:2 / 4:2），
> 但 1.0s 时间制自对弈 3:5 落败、v12 联合验收 jimmie 从 2/2 掉到 2/4。
> 整体 13/16 (81%) 略高于 v11 的 6/8 (75%)，且 alice/bob 双 4/4，故保留；
> 但**不能声称它已被 Docker 证明更强**，随机对手的方差盖过了这个量级的差异。

---

## 5. 交付物与文件状态

**项目目录** `./Group114514/`
- `hex_ab.py` — 现役引擎（三层缓存 + check extension + urgency 评估）；
  旧版备份 `hex_ab_v10_backup.py`（无 check extension）、`hex_ab_v11_backup.py`（线性评估）
- `ABAgent.py` — 现役比赛 agent（含 `my_time_used` 按己方时钟计时）
- `cmd.txt` — 已改为 `python Group114514/ABAgent.py`
- `PPOAgent.py` — 已修复默认参数，实例化不再 TypeError（非现役）

**工作区**（本报告所在目录）
- `hex_ab_engine_demo.html` — 单文件自包含动画，含 5 个实战踩坑复盘面板，零外部依赖，浏览器直接打开
- `test_dist_semantics.py` / `test_protocol.py` / `test_time_budget.py` / `test_threat.py` — 离线回归（全绿）
- `selfplay_threat.py` — check-extension 新旧引擎自对弈（5:3）
- `eval_variants.py` / `order_variants.py` / `potential_variant.py` / `opening_test.py` — 变体淘汰赛
- `run_docker_real.py` / `run_match.sh` — Docker 验收驱动
- `final_verify_v8.txt` … `final_verify_v12.txt` / `final_verify_ALL.txt` — 各轮实测原始输出

---

## 6. 复现

```bash
# 离线回归（无需 Docker）
py -3.11 -B test_dist_semantics.py
py -3.11 -B test_protocol.py
py -3.11 -B test_time_budget.py
py -3.11 -B test_threat.py
py -3.11 -B selfplay_threat.py
py -3.11 -B eval_variants.py     # 固定深度评估函数淘汰赛
py -3.11 -B opening_test.py      # pie-rule 开局诊断（诊断用，未部署）

# Docker 实测（需 Docker Desktop 运行）
DOCKER_CONFIG=.docker_nocred py -3.11 run_docker_real.py \
    --games 4 --opps jimmie bob joni alice --no-build --engine ab \
    --time-limit 18.0 --ab-scale 4.0 --ab-depth 16 --timeout 900
```

## 7. 诚实边界

- alice 的 2 场 BLUE 胜利来自 **alice 自身在 turn 3 走非法 SWAP 被判负**（日志 `[Illegal move]`），
  不是棋盘上的对局胜利；真正靠棋力拿下的是 2 场 RED 局（4W 中含 2 场对手自爆）。
- **零败横扫没有达成**：v12 联合验收 jimmie 2/4、joni 3/4。`PASS ⇔ l==0 and u==0`
  对随机对手极严（单局 90% 胜率时，4 局全胜概率仅 66%）；四个对手都在某一轮
  单独拿到过零败 PASS，但没有在同一轮里同时成立。
- **pie-rule 已调查、未改动**：v12 的 jimmie 两败都发生在我们开场 `(5,5)` 被 SWAP 之后
  （课程 `Game._swap()` 只交换 socket↔颜色映射、不改棋子颜色，于是我方变 BLUE 且 0 子，
  对手 RED 白拿中心子）。11×11 Hex 里中心确实是被换边的开局。
  曾怀疑 `_should_swap()` 的「外围两圈不换」太宽（覆盖 72/121 格），并用引擎自评
  逐格检查得到「110/121 该换」；但**这个自评不是有效的开局强度判据**——
  `evaluate` 只看到「少一子 ≈ -25」，几乎处处相同，读不出开局强弱；
  「弱边角开局不该换」本身也符合标准 Hex 理论。故该怀疑不成立，规则保留。
  固定深度开局对照（`opening_test.py`）同样没有稳定收益（depth 3: 4/4 vs 3/4；
  depth 4: 3/4 vs 3/4），且 alice 两场白送胜利依赖它自己非法 SWAP，
  改换边规则可能反丢分。**结论：只记录、不改代码**，避免过度拟合噪声。
- 时间数据（节点吞吐、单步耗时）来自本机 2026-11 的实测，不同机器会有差异。
- 沙箱会拦截驱动清理 `logs/*.csv`（`SAFE_DELETE_FAIL_CLOSED`），但每局结果由 CSV 正常解析，
  `EXIT=0` 不受影响；这些日志因此被保留下来，反而成了逐帧诊断的证据。
