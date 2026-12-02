# Kai0 RTC v2：控制 / 推理 / 采集架构说明

> 对应实现：`scripts/eval_arx5_kai0_bimanual_rtc_v2.py`  
> 相关模块：`utils/kai0_rtc.py`、`modules/arx5_controller.py`、`scripts/eval_arx5_kai0_bimanual.py`（`_v1` 助手）  
> 文档目的：回看时快速理解「谁在什么频率做什么、数据怎么走、为什么这样设计」。

---

## 1. 一句话总览

系统拆成 **三层频率 + 三条线程**，中间用 **动作缓冲（StreamActionBuffer）** 和 **录制队列（record_q）** 解耦：

| 层级 | 频率（典型） | 职责 |
|------|-------------|------|
| 策略推理 | ~4 Hz | 调 policy server，拿到一段 action chunk，融入 buffer |
| 控制环 | 20 Hz | 每拍从 buffer 取 **1 步**，限幅后发给机器人；对齐绝对时间轴 |
| 底层控制器 | ~200 Hz | 对目标关节做插值，连续 `set_joint_position` |
| 录制 worker | 跟控制拍异步 | `get_obs` + 写 UMI zarr / model_traj（不挡下发） |

**核心原则：**

1. **控制热路径要短**：先发关节命令，再 `precise_wait`；重活（相机 obs / zarr）丢给录制线程。  
2. **推理和执行解耦**：推理慢没关系，只要 buffer 里还有未执行步；新 chunk 用 latency trim + 时间融合接上。  
3. **客户端只往控制器队列塞目标**；真正平滑跟轨由控制器插值器完成。

---

## 2. 进程与线程拓扑

```
┌─────────────────────────────────────────────────────────────────┐
│  eval 主进程 (Python)                                             │
│                                                                   │
│  ┌──────────────────┐   StreamActionBuffer   ┌────────────────┐ │
│  │ 推理线程 ~4Hz     │ ─────────────────────► │ 控制主循环 20Hz │ │
│  │ _infer_loop      │   integrate / pop       │ while True     │ │
│  │ policy.infer()   │                        │ _dispatch_cmd  │ │
│  └────────┬─────────┘                        └───────┬────────┘ │
│           │ WebSocket                                │          │
│           ▼                                          │ put 目标  │
│  ┌──────────────────┐                                │          │
│  │ Policy Server    │                                ▼          │
│  │ (RTC / JAX)      │                     ┌──────────────────┐  │
│  └──────────────────┘                     │ 录制线程          │  │
│                                           │ record_q worker  │  │
│           ▲ obs（不写 accumulator）        │ get_obs+zarr     │  │
│           │                               └────────┬─────────┘  │
│  ┌────────┴─────────┐   obs_lock 互斥 get_obs       │            │
│  │ Arx5Env + 相机   │ ◄────────────────────────────┘            │
│  └────────┬─────────┘                                           │
└───────────┼─────────────────────────────────────────────────────┘
            │ SharedMemoryQueue (input_queue)
            ▼
┌───────────────────────────────────────────┐
│ Arx5Controller 进程（每臂一个）              │
│  ~200Hz：采样 joint_interp → set_joint…   │
└───────────────────────────────────────────┘
```

### 2.1 三条线程（DAgger 路径 `run_dagger_v2`）

代码注释（约 L1135–1139）：

- **控制线程**（主函数 `while True`，20Hz）：读键 → pop 动作 → `_dispatch_cmd` → 入队录制 → 节流预览 → `precise_wait`  
- **推理线程**（`_infer_loop`，~4Hz）：拉策略 chunk 填 buffer；**不写** image/obs accumulator  
- **录制线程**（`_record_worker_loop`）：完整 `get_obs`（写 accumulator）+ zarr / model_traj；**禁止** `cv2.imshow`（非主线程会挂死）

纯 eval 路径 `run_rtc_v2` 通常只有 **推理 + 控制** 两线程；录制若开 `ModelTrajRecorder`，是在控制环内同步 `record_ctrl`（相对轻）。DAgger 因为还要写 UMI episode accumulator，才必须异步。

### 2.2 两条关键锁 / 队列

| 名字 | 作用 |
|------|------|
| `StreamActionBuffer.lock` | 推理 `integrate_new_chunk` 与控制 `pop_next_action` 互斥 |
| `obs_lock` | 控制 / 推理 / 录制 对 `env.get_obs` 互斥（避免并发改 `last_camera_data`） |
| `preview_lock` | 录制线程写 `latest_preview_obs`，控制主线程读来做 OpenCV 预览 |
| `record_q` | 容量约 40（~2s@20Hz）；满则 **丢录制帧**（`record_drop++`），**绝不阻塞**关节下发 |
| `prev_chunk_lock` | 保护 RTC 的 `rtc_prev_chunk`（上一推理 chunk，给下一拍 RTC guidance） |

---

## 3. 时间轴与 20Hz 节拍（`precise_wait` / `t_loop`）

### 3.1 绝对时间轴，不是「每次 sleep 50ms」

进入主循环前：

```python
t_loop = time.monotonic()   # 时间轴起点 t0
dt = 1.0 / frequency        # 20Hz → 0.05s
```

每拍末尾：

```python
t_loop += dt
precise_wait(t_loop)
```

`precise_wait(t_end)`（`utils/other_util.py`）：

1. 算剩余：`t_wait = t_end - now`  
2. 若 `t_wait > 0`：先粗 `sleep`，再自旋贴齐到 `t_end`  
3. 若已经超时：立刻返回（本拍 **overrun**）

因此理想拍点是：`t0, t0+50ms, t0+100ms, …`。本拍只花 12ms，就在 `precise_wait` 里等满剩余约 38ms；本拍已花 60ms，则不等，记 overrun，马上开下一拍。

### 3.2 两个延迟指标（看日志用）

| 指标 | 含义 | 手感关联 |
|------|------|----------|
| **overrun** | `now - t_loop > 0`（整拍超过 50ms） | 下一拍指令推迟 → 手臂「卡一下」 |
| **dispatch_lag** | 本拍起点 `t_period0` → `_dispatch_cmd` 完成 | 即使没 overrun，下发时刻抖动也会觉得抖 |

设计意图：下发要尽量靠近拍初；录制、预览、重 get_obs 都不能挡在 `_dispatch_cmd` 前面（DAgger 异步录制就是为这个）。

---

## 4. 推理路径（~4Hz）

### 4.1 何时推理

`_infer_loop` 循环条件：仅当 `executing and not drag_mode and not motion_busy` 才真正 infer；否则 `sleep(0.02)` 空转。

另有 **`action_epoch`**：每次停策略（S/B/回 init/进 drag 等）会 bump；推理途中若 epoch 变了，或已不在 executing，则 **丢弃** 本次结果，避免「旧 chunk 写进新状态」。

### 4.2 一次推理做什么

1. `get_obs(accumulate_images=False, accumulate_obs=False)` —— 只要最新观测，**不写** UMI accumulator（录制线程独占写）  
2. 组装 RTC observation：`prev_action_chunk`、`inference_delay`、`execute_horizon`、`max_guidance_weight`  
3. `policy.infer(payload)`（WebSocket → policy server）  
4. 用 RTT 更新 `_DelayTracker`：`pred_delay_steps ≈ round(median_rtt * frequency)`  
5. `buffer.integrate_new_chunk(actions, max_k=latency_k, min_m=min_smooth_steps)`  
6. 可选：`recorder.record_infer(...)` 写 infer sidecar npz  

### 4.3 RTC 相关字段（概念）

- **chunk / H**：模型一次输出的 horizon（如 50 步）  
- **execute_horizon (`exec_h`)**：RTC 侧「计划执行」长度，默认常取 chunk_size  
- **inference_delay**：用近期 RTT 中位数估计「推理期间控制环又走了几拍」，server 侧用来对齐 guidance  
- **prev_action_chunk**：上一块 actions，供 RTC 做时间上的衔接  

对齐官方思路见文件头注释；本仓库仍用 ZMQ/相机栈，不是 ROS2。

### 4.4 StreamActionBuffer（推理 ↔ 控制的桥梁）

实现：`utils/kai0_rtc.py` → `StreamActionBuffer`

**控制侧：** 每拍 `pop_next_action()` 取 1 个 14 维绝对关节目标；`k` 自增（表示「距上次 integrate 后已弹出几步」）。

**推理侧：** `integrate_new_chunk`：

1. **Latency trim**：丢掉新 chunk 前 `min(k, max_k)` 步（认为推理期间这些步已经「过期」）  
2. **Temporal blend**：与 buffer 里剩余旧轨迹重叠段做 smoothstep 加权融合，再接上新后缀  
3. `smooth_method="raw"` 则整段替换、不融合  

空 buffer 且有 `last_action` 时，会用 `last_action` 垫出 `min_m` 步再融合，避免第一拍硬切。

**重要：** 控制环每拍只执行 **一步**，不是整 chunk 一次性下发。

---

## 5. 控制路径（20Hz）

### 5.1 主循环骨架（DAgger）

伪流程：

```
t_loop = monotonic()
while True:
    t_period0 = monotonic()
    处理键盘 / Web 命令
    if motion_busy:  # 回 init 中
        轻量 get_obs + preview; t_loop+=dt; precise_wait; continue
    if recording and (drag or not executing):
        只入队 DRAG/HOLD 录制; precise_wait; continue
    # POLICY 执行
    measured = measured_state()
    处理 soft-resume / reanchor / buffer 空 → 可能 hold 一拍
    act = buffer.pop_next_action()
    guarded = _guard_one(act, anchor, ...)   # 限步长 + 夹爪规则
    _dispatch_cmd(guarded)                   # 动手臂
    _finish_tick_after_dispatch(...)         # 入队录制 + preview + precise_wait
```

### 5.2 限幅 `_guard_one`

把策略原始 `act` 相对 `anchor`（通常是 `last_commanded`，必要时 reanchor 到 `measured`）做：

- 每关节步长上限 `max_joint_step`（可按臂 soft 衰减）  
- 夹爪开合阈值 / grasp / tighten 规则  

输出 `guarded` 才是真正下发的 14 维目标。

### 5.3 下发：`tick` vs `schedule`

CLI：`--dispatch`，默认 **`schedule`**；示例/推荐常写 **`--dispatch tick`**。

```python
use_immediate = (dispatch == "tick")
```

| 模式 | API | 含义 |
|------|-----|------|
| **tick / immediate** | `command_joint_immediate(env, guarded, duration_s=dt)` | 「从现在起，在约 50ms 内插值到目标」；无墙钟 stamp |
| **schedule** | `command_joint_actions(..., timestamps=[target_t])` | 「在绝对墙钟时刻到达」 |

`command_joint_immediate`（`eval_arx5_kai0_bimanual.py`）：拆成左右各 7 维，分别调用 `robot.set_joint_immediate`。

### 5.4 Soft resume / reanchor / empty buffer

- **Soft resume**（R 恢复或 C 开局后一段）：先纯 hold 若干拍，再逐步放宽 `max_joint_step`，避免第一 chunk 猛追。  
- **Reanchor**：跟踪误差大时把 anchor 钉到 measured；若 `|act-meas|` 过大则 flush buffer 并 hold 等新 infer。  
- **Buffer empty**：本拍不下策略步，hold 当前姿态，等推理补货。

### 5.5 键位（DAgger）

| 键 | 行为 |
|----|------|
| C | 开始 episode + 开策略 |
| D | 进入拖拽干预 |
| R | 退出拖拽，恢复策略（soft） |
| S | 保存 episode，并回 init |
| B | 丢弃 episode；再按 Enter 回 init |
| Enter | 空闲时回 init |
| Q | 退出 |

`motion_busy`（回 init 途中）除 Q 外全部忽略，避免与运动冲突。

---

## 6. 底层控制器（~200Hz）

### 6.1 客户端发令：`set_joint_immediate`

`modules/arx5_controller.py`：

- 校验 7 维关节角  
- `duration_s` 默认 `1/frequency`  
- 往 `input_queue` put：`cmd=SET_JOINT_IMMEDIATE`，带 `duration`  

**注意：** 这只是 IPC；不直接驱动电机。

### 6.2 控制器进程收到后

`_set_joint_immediate_cmd`：

- `duration ≈ 0`：snap-hold —— 插值器钉在目标，并立刻 `set_joint_position(q)`  
- `duration > 0`：`joint_interp.drive_to_waypoint(..., t_arrive = now + duration)`  

主循环每拍（~200Hz）：

```python
if joint_control_active:
    joint_cmd = joint_interp(t_now)
    robot_client.set_joint_position(joint_cmd)
```

同一周期最多处理 **1 条** 输入队列命令（`get_k(1)`），保证控制频率。

### 6.3 「队列空」≠「松手不动」

- 输入队列空：没有新目标  
- 但 200Hz 仍在采样 **上一次** `joint_interp`  
- 轨迹走完后停在终点 → **伺服保持上次目标**，不是零力拖拽  

真正松力要进 gravity compensation / drag 等模式。

### 6.4 你在控制环里「主要工作」的直觉

对「动手臂」而言：每 20Hz 算出 `guarded`，塞进控制器队列；平滑由 200Hz 插值完成。  
同时控制环还负责：节拍对齐、限幅、模式机、把录制任务丢给 worker。

---

## 7. 采集 / 录制架构（DAgger）

### 7.1 为什么异步

早期在控制线程同步 `get_obs` + 写 accumulator/zarr，容易让单拍 >50ms → **overrun** → 手臂卡顿。  
Eval 不写 UMI `start_episode` accumulator，所以同样 20Hz 往往更顺。

异步后：

1. `_dispatch_cmd` 先完成  
2. `_enqueue_record_job`（`put_nowait`，满则丢）  
3. `_maybe_preview_from_cache`（主线程 OpenCV，用 worker 缓存帧）  
4. `precise_wait(t_loop)`  

### 7.2 一拍录制任务 `_DaggerRecordJob`

字段概要：`step, measured, act, guarded, mode, do_record, intervention, with_jpeg, status`。

Worker：

1. `obs_lock` 内 `get_obs(accumulate_images=True, accumulate_obs=True)`  
2. 更新 `latest_preview_obs`  
3. `record_pose_action` → UMI pose/action accumulator  
4. intervention 标签同步  
5. `ModelTrajRecorder.record_ctrl`（关节 / mode 等 sidecar）  
6. Web JPEG；**不做** `cv2.imshow`

### 7.3 Episode 边界

- **开始 C**：`env.start_episode(...)` + `recorder.start_episode`；开 `executing` / `recording`  
- **保存 S**：先 `_drain_record_queue` 等 worker 清空，再 `end_episode` 落盘，再回 init  
- **中止 B**：同样需 drain，避免写一半  

落盘位置（典型）：

- UMI 主数据：`--output` 下的 replay buffer / episode zarr  
- `model_traj/replay_buffer.zarr`：控制拍级轨迹（可选关 `--no-save-model-traj`）  
- `model_traj/infer/episode_XXXX.npz`：原始 infer chunk  

### 7.4 模式标签（录进数据）

| mode | 含义 |
|------|------|
| POLICY | 策略下发 |
| DRAG | 人工拖拽 |
| HOLD | 保持 / soft / 等 buffer |
| EMPTY | buffer 空时的 hold 变体 |

训练 / 分析时常结合 `intervention` 标签区分人机段落。

---

## 8. Eval vs DAgger 对照

| 项目 | Eval (`run_rtc_v2`) | DAgger (`run_dagger_v2`) |
|------|---------------------|---------------------------|
| 推理 + buffer | ✅ 同结构 | ✅ |
| 20Hz + precise_wait | ✅ | ✅ |
| dispatch tick/schedule | ✅ | ✅ |
| 拖拽干预 | ❌ | ✅ D/R |
| UMI episode accumulator | 通常不写重路径 | ✅ 异步 worker |
| OpenCV preview | 控制环内 | 主线程 + worker 缓存 |
| 卡顿主因 | 较少 | 曾因同步录制 overrun（已异步修复） |

---

## 9. 端到端数据流（POLICY 一拍）

```
[Infer ~4Hz]
  obs(轻量) → RTC payload → policy.infer → actions[H,14]
       → integrate_new_chunk → StreamActionBuffer

[Control 20Hz]
  measured ← robot
  act ← pop_next_action()          # 1 步
  guarded ← guard(act, anchor)
  command_joint_immediate(guarded, duration=dt)
       → 每臂 input_queue SET_JOINT_IMMEDIATE

[Controller ~200Hz]
  joint_interp 更新 / 采样
  set_joint_position(joint_cmd) 连续跟轨

[Record async]
  job(measured, act, guarded, mode) → record_q
  worker: get_obs(accumulate) → zarr / traj
  ctrl: preview from cache → precise_wait(t_loop)
```

---

## 10. 常用启动示例

```bash
# Eval（推荐 tick）
conda activate umi-arx
python scripts/eval_arx5_kai0_bimanual_rtc_v2.py \
  --policy-ip 127.0.0.1 --policy-port 8000 \
  --robot-ports 8765,8766 --camera-reorder 0,1 \
  --frequency 20 --inference-rate 4 \
  --dispatch tick \
  --chunk-size 50 \
  --output data_local/kai0_eval

# DAgger
python scripts/eval_arx5_kai0_bimanual_rtc_v2.py \
  --policy-ip 127.0.0.1 --policy-port 8000 \
  --robot-ports 8765,8766 --camera-reorder 0,1 \
  --frequency 20 --inference-rate 4 --dispatch tick \
  --dagger --output /path/to/kai0_dagger
```

启动日志里看：`dispatch=tick|schedule`、`ctrl=20Hz infer=4Hz`、后续 `[dagger/ctrl]` 的 `overrun` / `dispatch_lag` / `record_drop` / `w_obs` / `w_job`。

健康采集大致期望：`record_drop≈0`，`w_obs/w_job` 数毫秒级，`overrun` 很少。

---

## 11. 关键源码索引

| 主题 | 位置 |
|------|------|
| 文件头 / CLI 示例 | `scripts/eval_arx5_kai0_bimanual_rtc_v2.py` L1–58, L2756+ |
| DAgger 主循环 | `run_dagger_v2`，约 L1067+ |
| 推理循环 | `_infer_loop`，约 L1682+ |
| 下发 | `_dispatch_cmd`，约 L2136+ |
| 拍尾 / 录制入队 | `_finish_tick_after_dispatch`，约 L1352+ |
| 录制 worker | `_record_worker_loop`，约 L1290+ |
| Action buffer | `utils/kai0_rtc.py` → `StreamActionBuffer` |
| precise_wait | `utils/other_util.py` |
| 双臂 immediate 封装 | `scripts/eval_arx5_kai0_bimanual.py` → `command_joint_immediate` |
| 控制器 immediate | `modules/arx5_controller.py` → `set_joint_immediate` / `_set_joint_immediate_cmd` |
| 抖动笔记（历史） | `docs/kai0_rtc_jitter_notes.md` |

---

## 12. 回看时可用的心智模型

1. **推理写仓库，控制取货，控制器送货**：buffer 是仓库；控制每拍取一件；控制器用 200Hz 平滑送到门口。  
2. **`t_loop` 是节拍器指针**；`precise_wait` 等到指针，而不是无脑睡 50ms。  
3. **`duration` 管「怎么到」**（插值窗 / 钉住），不管「动不动」；队列空则继续跟旧轨迹终点。  
4. **录制可以丢帧，关节尽量不晚发**：`record_drop` 可接受；`overrun` 优先治。  
5. **OpenCV 只在主线程**：worker 只缓存 obs，控制线程节流 `imshow`。

---

*文档生成依据仓库当前 RTC v2 / DAgger 异步录制实现；若后续改默认 dispatch、队列策略或线程划分，请同步改本节。*
