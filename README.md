# OmniContact2SuperMimic · carry-v8.4

**`carry-v8.4`** 面向 Unitree G1 的复杂室内多尺寸箱体（`≤ 40 cm`）全身搬运、自主绕障与跨越地面杂物任务：沿用 V7.3 Ultra 的世界模型（8 步预测监督 + 32 步想象优化）与全身跟踪策略，结合 **CF-Gen v8** 在上游自动完成「空手远距绕障走位 → 实体桌面平滑抓取 → 跨过多道墙到墙封死地面杂物 → 避障放置并站稳保持」的全身参考规划。[V7.3 Ultra 架构及原始实验](docs/omnicontact-to-v7.3-ultra.md)

![carry-v8.4 MuJoCo 物理仿真演示](docs/media/carry-v8.4-demo.gif)

> 上图为真实 MuJoCo 物理引擎下的 `weights_best_val.pt`（`iter 3000`）闭环 rollout（2.5x 倍速）：先后展示客厅双杂物跨越（`34×32×34 cm` 大箱）与工作室连续三道封死杂物门（`32×28×28 cm`），全程包含**远距随机出生 + 入口家具空手绕行 + 多道地面杂物跨障 + 0 碰撞 0 掉箱放置**。

在带真实全场景物理碰撞的 MuJoCo 测试中，`carry-v8.4` 最优权重（`iter 3000`）取得：
- **48 局未见过封死杂物 + 远距出生 + 开局双点直视测试集（`seed=99501`）**：**`48/48 (100.0%)` 官方搬运成功**、**`46/48 (95.83%)` 严格零碰撞成功**，**`0` 掉箱、`0` 摔倒**，平均终点误差 `0.1147 m`（对比 V3 zero-shot 仅 `14/48 = 29.17%` 官方 / `1/48 = 2.08%` 严格零碰撞）。
- **96 局低矮隔断室内多尺寸回归测试集（`seed=99301`）**：**`94/96 (97.92%)` 官方与严格零碰撞成功**，全程 **`0` 障碍碰撞、`0` 摔倒**，平均终点误差 `0.1078 m`。

[快速复现](#快速复现) · [核心改动](#核心改动) · [实验结果](#实验结果)

---

## 快速复现

GPU 训练使用 Linux、Python 3.11、RTX 3090 与 PyTorch 2.7.0 + CUDA 12.8；参考包生成与物理评测使用 CPU MuJoCo。

```bash
git clone -b carry-v8.4 https://github.com/Solivaman/OmniContact2SuperMimic.git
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
export RUN_DIR="$PWD/runs/carry-v8.4"
```

### 1. 生成 V4 参考训练包与验证包

混合比例为 **60% 封死杂物 + 远距出生复杂房间（6 类） / 30% 低墙室内多尺寸场景（10 类） / 10% 跨栏与直线锚点（2 类）**，箱体各边长随机采样 `≤ 40 cm`。参考生成器会自动过滤并确保足-杂物净空 `>= 0.045 m`、腿-箱净空 `>= 0.020 m`、箱-障净空 `>= 0.040 m` 以及实体桌无过度穿透。[V4 打包脚本](scripts/generate_v8_v4_clutter_pack.py)

```bash
PYTHONPATH="$PWD:$SIM_ROOT" python scripts/generate_v8_v4_clutter_pack.py \
  --sim-root "$SIM_ROOT" --mode train --seed 94001 --workers 12 \
  --solid-tables --output "$PACK_DIR/v8_v4_clutter_train_800.npz"

PYTHONPATH="$PWD:$SIM_ROOT" python scripts/generate_v8_v4_clutter_pack.py \
  --sim-root "$SIM_ROOT" --mode val --seed 94002 --workers 12 \
  --solid-tables --output "$PACK_DIR/v8_v4_clutter_val_80.npz"
```

### 2. 5000 步微调训练

以 V3 最优权重作为 `INIT_WEIGHTS`，启用实体台面物理碰撞（`--solid-tables`）、稳态放箱保持（`--place-hold-steps 100`）、高抬脚跟踪与单边惩罚（`--swing-z-penalty-weight 4.0 --swing-z-term-m 0.14`），并开启每 1000 步归档与验证最优权重保存（`--archive-weights-every 1000`）。[训练入口](carrywm/train_v7.py)

```bash
python -u -m carrywm.train_v7 \
  --ultra --solid-tables --place-hold-steps 100 \
  --sim-root "$SIM_ROOT" --motion-dir "$MOTION_DIR" --motion-split all \
  --cfgen-train-pack "$PACK_DIR/v8_v4_clutter_train_800.npz" \
  --val-pack "$PACK_DIR/v8_v4_clutter_val_80.npz" --cfgen-ratio 1.0 \
  --init-weights "${INIT_WEIGHTS:?Set INIT_WEIGHTS to V3 weights_best_val.pt}" \
  --output-dir "$RUN_DIR" --iterations 5000 --seed 42 \
  --lr 5e-5 --lr-schedule cosine --lr-cosine-frac 0.85 --lr-final-frac 0.05 \
  --ankle-pos-weight 1.0 --swing-z-penalty-weight 4.0 --swing-z-term-m 0.14 \
  --balance-reward-weight 0.5 --action-rate-weight -0.25 --action-l2-weight -0.005 \
  --eval-every 1000 --eval-episodes 80 --eval-workers 12 --recovery-workers 12 \
  --save-every 50 --full-save-every 200 --archive-weights-every 1000
```

### 3. 全碰撞 MuJoCo 物理评测与单元测试

```bash
# 48 局封死地面杂物 + 远距出生复杂房间评测
PYTHONPATH="$PWD:$PWD/scripts/benchmarks:$SIM_ROOT" \
python scripts/benchmarks/eval_clutter_complex_v8.py \
  --sim-root "$SIM_ROOT" --checkpoint "$RUN_DIR/weights_best_val.pt" \
  --seed 99501 --per-terrain 8 --workers 12 \
  --output-dir results/eval_v4_clutter48

# 96 局室内多尺寸回归评测
PYTHONPATH="$PWD:$PWD/scripts/benchmarks:$SIM_ROOT" \
python scripts/benchmarks/eval_indoor_multisize_v8.py \
  --sim-root "$SIM_ROOT" --checkpoint "$RUN_DIR/weights_best_val.pt" \
  --seed 99301 --per-terrain 8 --workers 12 \
  --output-dir results/eval_v4_indoor96

# 规划几何、视线可见性与单步动力学单测
MUJOCO_GL=egl PYTHONPATH="$PWD:$PWD/scripts/benchmarks:$SIM_ROOT" \
python -m pytest -v tests/test_v8_clutter_complex.py tests/test_v8_stepover.py tests/test_v8_indoor_multisize.py
```

---

## 核心改动

| 模块 | `carry-v8.4` 实现要点 | 主要文件 |
| --- | --- | --- |
| **墙到墙封死地面杂物** | 设计书堆/鞋履、瑜伽垫背包、玩具箱、工具线缆、行李包裹 5 类真实地面杂物；关口两侧隔墙封死至房间外墙（自动测试验证侧面无绕行缝隙），迫使必须正跨 | [clutter_scenes_v8.py](carrywm/clutter_scenes_v8.py) · [scene_visuals_v8.py](carrywm/scene_visuals_v8.py) |
| **远距出生与 Phase 11 绕障** | 出生在 `1.65–2.9 m` 远端入口家具后方随机位姿；空手 `pelvis_only` 势场先原位对齐朝向（豁免原地转向误判卡死），再绕过入口障碍走位抓取 | [potential_field_v8.py](carrywm/potential_field_v8.py) · [avoid_cfgen_v8.py](carrywm/avoid_cfgen_v8.py) |
| **开局双目标视线与低矮化室内** | 内置 `check_initial_visibility` 检验机器人头高 `1.24 m` 处的 `±34°` 前向视场与 3D 视线，所有 6 类杂物房间与 10 类室内场景内部墙体/中岛均限高 `0.45–0.50 m`，开局同时直视 `table1` 与 `table2` | [clutter_scenes_v8.py](carrywm/clutter_scenes_v8.py) · [indoor_scenes_v8.py](carrywm/indoor_scenes_v8.py) |
| **高宽杂物跨障与腿箱自适应抬升** | 对宽厚/较高杂物采用平台钟形摆动弧（净空 `0.095 m`、34 帧），并按逐帧大腿-箱底间隙循环自适应抬高箱体至 `>= 0.024 m`（平滑至 Substage E），同时保持普通低栏低漂移与低箱腰高水平抓持 IK | [stepover_v8.py](carrywm/stepover_v8.py) · [avoid_cfgen_v8.py](carrywm/avoid_cfgen_v8.py) |
| **全流程归档与物理评测** | 训练支持 `--archive-weights-every` 归档各千步权重及 `weights_best_val.pt`；评测脚本补齐多杂物逐帧足底净空检查与 `<= 40 cm` 多尺寸支持 | [train.py](carrywm/train.py) · [train_v4.py](carrywm/train_v4.py) · [eval_solidtable_v8_20cm.py](scripts/benchmarks/eval_solidtable_v8_20cm.py) |

![carry-v8.4 初始第一人称双目标直视预览](docs/media/carry-v8.4-firstperson-los.png)

> 6 类封死杂物复杂房间在 `t=0` 时刻的机器人第一人称视野：开局即可同时无遮挡看到前景待抓取纸箱（`table1`）与远端目标放箱台（`table2`）。

---

## 实验结果

以下所有数字均在带真实墙体、家具、地面杂物及实体桌柱碰撞的 CPU MuJoCo 环境中测得。

### 1. 封死地面杂物 + 远距出生 + 双点直视（48 局，`seed=99501`）

| 策略权重 | 官方搬运成功率 | 严格零碰撞成功率 | 碰杂物 / 墙 / 家具 / 桌柱 | 掉箱 / 摔倒 | 平均终位误差 |
| --- | ---: | ---: | :---: | :---: | ---: |
| V3 Zero-Shot（微调前基线） | 14/48 (29.17%) | 1/48 (2.08%) | — | 前期摔倒 31 局 | — |
| `carry-v8.4` (`weights_iter5000.pt`) | 46/48 (95.83%) | 41/48 (85.42%) | 3 / 2 / 0 / 0 | 3 / 0 | 0.1272 m |
| **`carry-v8.4` (`weights_best_val.pt`, iter 3000)** | **48/48 (100.0%)** | **46/48 (95.83%)** | **2 / 0 / 0 / 0** | **0 / 0** | **0.1147 m** |

`weights_best_val.pt`（`iter 3000`）分房间明细：

| 场景类别 | 官方成功 | 严格零碰撞成功 | 碰撞与掉落 |
| --- | :---: | :---: | --- |
| `clutter_living_double_stepover`（客厅双杂物） | 8/8 | **8/8 (100.0%)** | 全零 |
| `clutter_apartment_two_room`（双室公寓） | 8/8 | **8/8 (100.0%)** | 全零 |
| `clutter_studio_triple_gauntlet`（工作室三连杂物门） | 8/8 | **8/8 (100.0%)** | 全零 |
| `clutter_narrow_zigzag_corridor`（Z 字窄廊） | 8/8 | **8/8 (100.0%)** | 全零 |
| `clutter_kitchen_dining_maze`（餐厨绕障） | 8/8 | **8/8 (100.0%)** | 全零 |
| `clutter_tall_wide_stress`（超高宽杂物压力） | 8/8 | 6/8 (75.0%) | 轻擦杂物 2 次，0 掉箱 0 摔倒 |

### 2. 低墙室内多尺寸回归评测（96 局，12 类场景各 8 局，`seed=99301`）

使用同一 `weights_best_val.pt`（`iter 3000`）在低墙调整后的 12 类 V3 室内与锚点基准上评测：
- **总指标**：**`94/96 (97.92%)` 官方成功 & 严格零碰撞成功**，**`0` 碰障碍/墙/桌柱、`0` 摔倒**，平均终点误差 **`0.1078 m`**。
- **分项情况**：10 个类别取得 **`8/8 (100.0%)`** 严格零碰撞；仅最窄通道跨障 `hosig_narrow_corridor_hurdle`（`7/8`）与 `scenemi_narrow_s_hurdle`（`7/8`）在 `40 cm` 极限大箱中各出现 1 次 `carry_drop`。
