# OmniContact2SuperMimic V8 · 搬箱绕障与低栏跨越

V8 面向 Unitree G1 的三类搬箱场景：平地绕障、低栏跨越和实体台面取放。它沿用 V7.3 Ultra 的全身跟踪策略与世界模型训练，把障碍物的已知几何交给 CF-Gen 生成参考，再用 CF-Track 执行。[V7.3 Ultra 架构及原始实验](docs/omnicontact-to-v7.3-ultra.md)

平地绕障的最好记录是 **31/32 局无碰撞搬运成功**。已完成的跨栏物理评测中，10k 微调策略 **3/20 局搬运到位、0/20 局无碰撞成功**，实际抬脚轨迹仍有碰栏。

[训练](#训练) · [默认测试](#默认测试) · [V8 的改动](#v8-的改动) · [实验结果](#实验结果)

## 快速复现

GPU 训练使用 Linux、Python 3.11 和 NVIDIA CUDA 显卡。正式实验使用 RTX 3090 与 PyTorch 2.7.0 + CUDA 12.8。规划检查和默认评测使用 CPU MuJoCo。

```bash
git clone -b v8-stepover https://github.com/Solivaman/OmniContact2SuperMimic.git
cd OmniContact2SuperMimic
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy scipy pyyaml onnxruntime \
  mujoco==3.10.0 mujoco-warp==3.10.0.1 warp-lang==1.14.0

git clone https://github.com/Ingrid789/OmniContact_sim2sim.git ../OmniContact_sim2sim
git -C ../OmniContact_sim2sim checkout 1cf9ddd4067cbe5710b1f475e96f9c69f88055e2
export SIM_ROOT="$(cd ../OmniContact_sim2sim && pwd)"
export MOTION_DIR="$PWD/assets/data/box/case1_carry"
export PACK_DIR="$PWD/data_packs"
export MIXED_RUN="$PWD/runs/v8-mixed-20cm"
export SOLID_RUN="$PWD/runs/v8-solidtable-20cm"
```

`MOTION_DIR` 指向官方 `case1_carry` 数据目录。若只做 CPU 规划或评测，可从 PyPI 安装 `torch==2.7.0 numpy scipy pyyaml onnxruntime mujoco==3.10.0`。代码、权重接口和训练命令在本仓库，Ultra 初始权重以及各次 V8 训练检查点需要单独准备。[官方资产下载](https://github.com/Ingrid789/OmniContact#-data-preparation) · [Ultra 预训练](https://github.com/Solivaman/OmniContact2SuperMimic/tree/v7.3-ultra#从零训练-ultra)

### 训练

**1. 生成混合参考和固定验证包。** 箱子统一为 20 cm 立方体。普通混合训练包包含 400 条跨栏、320 条绕行、80 条直线参考。实体台面训练包包含 280 条跨栏、240 条绕行、200 条组合场景和 80 条直线参考。两个阶段各有 80 条独立验证参考。[参考包生成脚本](scripts/generate_v8_stepover_20cm_pack.py)

```bash
python -m scripts.generate_v8_stepover_20cm_pack \
  --sim-root "$SIM_ROOT" --mode train --seed 85001 --workers 12 \
  --output "$PACK_DIR/v8_mixed_train.npz"
python -m scripts.generate_v8_stepover_20cm_pack \
  --sim-root "$SIM_ROOT" --mode val --seed 85002 --workers 12 \
  --output "$PACK_DIR/v8_mixed_val.npz"

python -m scripts.generate_v8_stepover_20cm_pack \
  --sim-root "$SIM_ROOT" --mode train --solid-tables --seed 86001 --workers 12 \
  --output "$PACK_DIR/v8_solid_train.npz"
python -m scripts.generate_v8_stepover_20cm_pack \
  --sim-root "$SIM_ROOT" --mode val --solid-tables --seed 86002 --workers 12 \
  --output "$PACK_DIR/v8_solid_val.npz"
```

**2. 从 Ultra 权重微调普通混合场景。** 正式训练读取的是 Ultra 30k 运行中的轻量 `weights.pt`。设置 `ULTRA_WEIGHTS` 为已有的兼容 Ultra 权重路径。`--init-weights` 加载 WM、actor、critic 及其归一化状态，同时重新初始化优化器和回放，从新一轮训练开始。两阶段均使用 2048 个 Warp 环境、100% 生成参考和 seed 42。[训练入口](carrywm/train_v7.py) · [初始化与采集](carrywm/train_v4.py)

```bash
python -u -m carrywm.train_v7 \
  --ultra --device cuda:0 --precision bf16 \
  --sim-root "$SIM_ROOT" --motion-dir "$MOTION_DIR" --motion-split all \
  --cfgen-train-pack "$PACK_DIR/v8_mixed_train.npz" \
  --val-pack "$PACK_DIR/v8_mixed_val.npz" --cfgen-ratio 1.0 \
  --init-weights "${ULTRA_WEIGHTS:?Set ULTRA_WEIGHTS to an Ultra checkpoint}" \
  --output-dir "$MIXED_RUN" --iterations 20000 --seed 42 \
  --lr 1.5e-4 --lr-schedule cosine --lr-cosine-frac 0.8 --lr-final-frac 0.04 \
  --ankle-pos-weight 1.0 --swing-z-penalty-weight 4.0 --swing-z-term-m 0.14 \
  --eval-every 1000 --eval-workers 12 --recovery-workers 12 \
  --save-every 50 --full-save-every 200
```

**3. 从普通混合阶段的 6000 轮检查点微调实体台面。** 第一阶段按 20k 配置计算学习率。在第 6000 轮的 `latest.pt` 写完后、被后续检查点替换前，单独归档并设为 `MIXED_6K_WEIGHTS`。正式实验使用的是该节点的轻量权重归档，全量检查点也可用于初始化。[检查点保存与恢复](carrywm/train_v4.py)

```bash
python -u -m carrywm.train_v7 \
  --ultra --solid-tables --device cuda:0 --precision bf16 \
  --sim-root "$SIM_ROOT" --motion-dir "$MOTION_DIR" --motion-split all \
  --cfgen-train-pack "$PACK_DIR/v8_solid_train.npz" \
  --val-pack "$PACK_DIR/v8_solid_val.npz" --cfgen-ratio 1.0 \
  --init-weights "${MIXED_6K_WEIGHTS:?Set MIXED_6K_WEIGHTS to the 6000-step checkpoint}" \
  --output-dir "$SOLID_RUN" --iterations 10000 --seed 42 \
  --lr 1e-4 --lr-schedule cosine --lr-cosine-frac 0.85 --lr-final-frac 0.05 \
  --ankle-pos-weight 1.0 --swing-z-penalty-weight 4.0 --swing-z-term-m 0.14 \
  --eval-every 1000 --eval-workers 12 --recovery-workers 12 \
  --save-every 50 --full-save-every 200
```

训练输出含 `metrics.jsonl`、轻量 `weights.pt` 和可续训的 `latest.pt`。同一阶段断点续训时，沿用原配置和输出目录，把 `--init-weights` 换成 `--resume "<该阶段输出目录>/latest.pt"`。

### 默认测试

**跨栏物理评测。** 设 `CHECKPOINT` 为要评测的权重。固定 seed 42、20 cm 箱、5 类场景各 4 局。两种规划器使用同一个 actor，均在带真实障碍碰撞的 CPU MuJoCo 场景执行。默认套件采用标准取放台，实体取放台的训练内验证由上一节的 `--solid-tables --val-pack` 配置触发。[跨栏评测脚本](scripts/benchmarks/eval_carry_stepover_v8.py)

```bash
PYTHONPATH=. python scripts/benchmarks/eval_carry_stepover_v8.py \
  --sim-root "$SIM_ROOT" --checkpoint "${CHECKPOINT:?Set CHECKPOINT to an Ultra or V8 checkpoint}" \
  --box-size-cm 20 --seed 42 --per-variant 4 --workers 4 \
  --output results/stepover-20cm.json
```

**无权重的规划检查。** 以下命令抽取每类一个场景，输出参考足底净空、腿箱净空及抓持可行性。

```bash
PYTHONPATH=. python scripts/benchmarks/eval_carry_stepover_v8.py \
  --sim-root "$SIM_ROOT" --box-size-cm 20 --seed 42 --per-variant 1 --workers 1 \
  --kinematic-only --output results/stepover-kinematic-smoke.json
```

**平地绕障对照。** 同一 actor 上对照 V7 直线参考、只给骨盆做势场规划和人箱耦合规划。以下命令复现对应的 32 局测试设置。[绕障评测脚本](scripts/benchmarks/eval_carry_avoid_v8.py)

```bash
PYTHONPATH=. python scripts/benchmarks/eval_carry_avoid_v8.py \
  --sim-root "$SIM_ROOT" --checkpoint "${CHECKPOINT:?Set CHECKPOINT to the checkpoint to evaluate}" \
  --seed 42 --per-scene 8 --workers 8 --output results/avoid.json
```

需要检查动作细节时，可用并排回放渲染参考与策略执行。渲染另需 Pillow 和 ffmpeg，可用 `--policy-label` 指定实际检查点名称。[回放渲染脚本](scripts/benchmarks/render_carry_20cm_zeroshot.py)

## V8 的改动

| 环节 | V8 实现 |
| --- | --- |
| 平地绕障 | 场景由箱形障碍、圆柱、低栏和台面组成。二维势场先在膨胀占据栅格上计算到目标的测地距离，再用原始 SDF 给人体采样点和箱体轮廓提供排斥方向。耦合规划同时更新骨盆的位置和朝向以及随抓姿运动的箱体 OBB，检查走廊和转弯净空 |
| 低栏跨越 | 把可跨过的低栏作为带高度的几何处理。CF-Gen 在搬运段插入移重心抬箱、左脚跨越、双支撑换重、右脚跨越和回到正常搬运姿势。根据 3D SDF 检查足底摆动弧，用逐帧有界 IK 约束支撑脚、摆动脚和双掌抓持，并检查腿与箱子是否太近 |
| 实体取放台 | 增加从桌面延伸至地面的碰撞几何。规划时分别考虑人体避开台体和抬高后的箱子越过桌面，放置后规划退让。参考包生成会用 MuJoCo 抽帧检查手腕、躯干和腿与台体的过度穿透 |
| 策略与世界模型 | Actor 输入维持 11 帧、每帧 122 维的全身与箱体参考，解码端使用 10 帧观测。障碍几何由规划器消化进参考。WM 和 actor 的主体结构以及 8 步监督、32 步想象训练沿用 Ultra |
| 跨栏跟踪 | 混合阶段加入踝部位置跟踪和高抬脚不足的单边惩罚。对于参考踝高超过 0.20 m 的帧，0.14 m 的高度缺口用于 Warp 的硬终止和想象轨迹的软终止归一化。加入踝部正奖励后同步提高 critic 的价值上限 |
| 训练与评测的几何边界 | 训练包保存轨迹、阶段、合法起点、箱体和台面信息。当前 Warp 训练不会为每个片段注入栏杆或绕行障碍的碰撞体，启用实体台面时会模拟台体碰撞。专项 CPU 评测把栏杆、箱形障碍和圆柱加入物理场景，并直接计数碰撞 |

[障碍几何与碰撞](carrywm/obstacles_v8.py) · [二维势场](carrywm/potential_field_v8.py) · [CF-Gen 流程](carrywm/avoid_cfgen_v8.py) · [跨栏 IK](carrywm/stepover_v8.py) · [奖励](carrywm/model.py) · [软终止](carrywm/v5.py) · [Warp 采集](carrywm/warp_sim.py)

势场与部分障碍场景借鉴 Click-and-Traverse。V8 的耦合规划将箱体尺寸、转弯净空和抓持姿态纳入同一个搬运参考。[Click-and-Traverse](https://github.com/GalaxyGeneralRobotics/Click-and-Traverse)

## 实验结果

### 平地绕障，32 局物理仿真

同一个 V8 Avoid 14k actor，改变规划器。无碰撞成功要求到达目标、未摔倒，而且机器人与箱子都未碰到场景障碍。终点误差单位为 m。

| 参考规划器 | 搬运成功 | 无碰撞成功 | 平均终点箱位误差 |
| --- | ---: | ---: | ---: |
| V7 直线 | 21.88% | 15.62% | 1.4044 |
| V8 仅骨盆势场 | 100.00% | 87.50% | 0.0772 |
| V8 人箱耦合势场 | 96.88% | 96.88%（31/32） | 0.1337 |

V8 Avoid 20k 使用耦合规划也得到 31/32 次无碰撞成功。仅骨盆规划达到更多终点，但转弯时更容易让箱体擦到障碍。耦合规划的结果应结合无碰撞成功率解读。

### 低栏跨越，20 局物理仿真

20 cm 立方箱、5 类场景各 4 局。表中均使用 V8 跨栏参考。脚栏碰撞率统计的是出现过机器人碰栏的回合比例。搬运成功要求未摔倒且箱子最终距目标 <0.20 m，无碰撞成功还排除机器人碰栏或碰墙、箱子碰障碍。

| Actor 检查点 | 搬运成功 | 无碰撞成功 | 碰栏率 | 跌倒率 | 平均终点箱位误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ultra 30k 系列零样本（实际 29950 轮） | 0/20 | 0/20 | 100% | 100% | 0.8304 m |
| V8 跨栏微调 5k | 0/20 | 0/20 | 100% | 90% | 0.7831 m |
| V8 跨栏微调 10k | 3/20 | 0/20 | 100% | 35% | 0.6474 m |

3 次搬运成功都来自 `cat_hurdle0`（3/4）。同一个 10k actor 使用 V7 平地参考时为 0/20。在另一个 20 局、混合箱尺寸的纯运动学检查中，平均最小参考足底净空从 V7 的 −2.51 cm 提高到 V8 的 **8.06 cm**。物理轨迹仍有碰栏。参考净空和实测执行净空分别由规划轨迹和仿真状态计算。

### 固定参考包验证

这些数字来自训练日志的 `eval/cfgen/success_rate`。它检验跟踪及取放任务，物理障碍套件使用上面两套专项评测。

| 训练配置 | 验证节点 | 成功数 |
| --- | ---: | ---: |
| 早期跨栏 600 条训练参考 | 10000 | 60/60（100%） |
| 普通混合 800 条训练参考 | 6000 | 80/80（100%） |
| 实体台面混合 800 条训练参考 | 3000 | 73/80（91.25%） |

实体台面数据来自已记录的 3000 轮检查点。跨栏物理表使用已完成的早期 10k 实验权重，尚无实体台面阶段的同口径 绕行与跨栏对照结果。所有表格均为仿真结果。
