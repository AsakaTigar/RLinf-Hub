# Newton 物理后端

[English](README.md) | [简体中文](README.zh-CN.md)

这个 [Newton](https://github.com/newton-physics/newton) 仿真环境在 CPU 或 CUDA 上批量运行相互隔离的球体场景。既可以独立运行，也可以通过 RLinf 的 `EnvWorker` 和 Ray 通道评估。

## 安装

在 RLinf-Hub 根目录下，使用 Python 3.12 环境安装固定版本的 Newton 1.8.0、Warp 和 Hydra。场景由代码生成，仿真以无窗口模式运行。CUDA 模式需要兼容的 NVIDIA 驱动。

```shell
python -m pip install -r envs/newton/requirements.txt
```

## 运行

在 RLinf-Hub 根目录运行默认配置，或用 Hydra 指定设备和批量大小。

```shell
python -m envs.newton.newton_env.smoke
python -m envs.newton.newton_env.smoke env.device=cuda env.num_envs=32
```

脚本检查动作响应、世界隔离、达到步数上限后的截断和重置，成功后输出 `Newton round trip passed`。通过 `env.max_episode_steps` 和 `chunk_steps` 可调整回合长度与每次调用的步数。

`chunk_step` 接收形状为 `[N, K, 3]` 的 NumPy 数组，表示 `N` 个世界在 `K` 步内的三轴归一化力指令。每步返回的观测包含形状为 `[N, 6]` 的 `states`，前 3 项是 XYZ 位置，后 3 项是线速度。

奖励为高度误差绝对值的相反数。奖励、终止和截断数组的形状均为 `[N, K]`。开启自动重置后，达到上限的世界会在分块末尾重置，最后一项 info 保留重置前的观测和布尔掩码。

## 接入 RLinf

在 Linux 或 WSL2 上使用 Python 3.12，从 RLinf-Hub 根目录安装指定版本的 RLinf 和评估所需依赖。

在带 NVIDIA 显卡的主机上，RLinf 通过 NCCL 传输数据，因此即便仿真使用 CPU，也要先安装 CUDA 版 PyTorch。

```shell
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
```

在同一个 Python 环境中安装 RLinf 和 Newton。

```shell
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 28dea4ba95a40111eb9e2c227d86fb63d329d083
python -m pip install -e ../RLinf gymnasium imageio regex
python -m pip install -r envs/newton/requirements.txt
```

选择 CPU 或 CUDA 启动单机评估。每个世界接收三组固定动作，回合长度设为 6 步，以验证回合在第二组动作中途截断的情况。

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip env.eval.device=cuda
```

两个 Ray actor 通过 RLinf 通道收发固定的三轴动作和观测。脚本核对重置前后的观测和回合长度，通过时输出 `Newton EnvWorker round trip passed`。

## PPO 短测

沿用同一个 RLinf Python 环境，在 RLinf-Hub 根目录运行以下命令。两条命令分别在默认 CUDA 场景中更新 1 轮和 12 轮。

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke ppo.updates=12
```

默认配置运行 4 个球体世界，每个世界采样 24 步，策略的随机种子为 7。RLinf 的训练 EnvWorker 通过通道返回 Newton 奖励。

小型 PyTorch actor-critic 使用 RLinf 的 GAE 和带裁剪的 PPO 损失，每轮采样后在 CPU 上做一次 Adam 更新。下一轮沿用更新后的策略和 Adam 状态。

确认损失和梯度均为有限值，且 actor 和 critic 两个输出头的参数均有变化后，脚本输出 `Newton PPO update passed`。

## 验证

在 RLinf-Hub 根目录运行 CPU 测试，覆盖 Hydra 配置、球体与地面接触、世界隔离、指定世界重置、分块边界和输入校验。

```shell
python -m pip install pytest
python -m pytest -q envs/newton/tests
```

在 Windows 和 Python 3.12 环境下，默认版 pytest 输出 `6 passed, 1 skipped`，跳过 CUDA 轨迹对比。独立的 `smoke` 命令以 4 个 CPU 世界和 32 个 CUDA 世界通过验证，GPU 为 NVIDIA GeForce RTX 5070 Ti。

两条 `worker_roundtrip` 命令均在 WSL2 的 Ubuntu 24.04 上通过验证，使用上述提交的 RLinf v0.4.0、Ray 2.60.1 和 PyTorch 2.11.0+cu128。每次运行包含 4 个世界，完成三轮动作与观测交换，并核对 4 个重置前的终止观测和重置结果。CUDA 仿真使用 RTX 5070 Ti。

12 轮 PPO 短测在相同的 WSL2 环境中通过。Adam 从第 1 步连续更新到第 12 步，共使用 1,152 条 Newton 状态转移。这 12 轮中，按环境步计算的各轮平均奖励为 `-0.077997` 到 `-0.072447`，总损失为 `0.323691` 到 `0.377660`，裁剪前的梯度范数为 `1.656645` 到 `2.276661`。两个输出头每轮的权重都有变化。

启用 CUDA 轨迹对比并运行完整测试。轨迹测试在 CPU 和 CUDA 上分别用原生 Newton 对照适配层，比较 96 步中的位置与线速度，覆盖地面接触，绝对容差为 `1e-6`。

```shell
NEWTON_TEST_CUDA=1 python -m pytest -q envs/newton/tests
```

在 WSL2 上，CPU 和 CUDA 的轨迹对比均通过。启用 CUDA 轨迹对比后，完整套件的 7 项测试全部通过。

每个批量大小用独立进程试跑三次，以测量 CUDA 适配层吞吐量。下表来自 WSL2 上的 RTX 5070 Ti。吞吐量包括观测读回，取三次中的中位数。内存取 Warp CUDA 内存池在三次试跑中报告的最高峰值。

```shell
for count in 32 128 512; do
  for trial in 1 2 3; do
    python -m envs.newton.newton_env.benchmark --num-envs "$count" --warmup 30 --steps 300
  done
done
```

| CUDA 世界数 | 每秒世界步数中位数 | Warp 内存池峰值（MiB） |
| ---: | ---: | ---: |
| 32 | 24,747 | 0.167 |
| 128 | 97,778 | 0.392 |
| 512 | 392,241 | 1.436 |

本次验证覆盖球体场景和单个随机种子的 PPO 短测。长时间训练和机器人任务留待后续验证。
