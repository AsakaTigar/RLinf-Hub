# Newton Physics Backend

[English](README.md) | [简体中文](README.zh-CN.md)

This [Newton](https://github.com/newton-physics/newton) environment batches independent sphere worlds on CPU or CUDA. Run it directly or evaluate it through RLinf's `EnvWorker` and Ray channels.

## Install

From the RLinf-Hub root, install the pinned Newton 1.8.0, Warp and Hydra dependencies in a Python 3.12 environment. The headless scene uses procedural shapes. CUDA runs require a compatible NVIDIA driver.

```shell
python -m pip install -r envs/newton/requirements.txt
```

## Run

From the RLinf-Hub root, run the default recipe or override the simulation device and batch size with Hydra.

```shell
python -m envs.newton.newton_env.smoke
python -m envs.newton.newton_env.smoke env.device=cuda env.num_envs=32
```

The script prints `Newton round trip passed` after it checks actuation, world isolation, time-limit truncation and reset. Set `env.max_episode_steps` and `chunk_steps` to change the horizon and number of actions per call.

Pass normalized XYZ force commands as a NumPy batch of shape `[N, K, 3]` to `chunk_step`, with `N` worlds and `K` steps. Each observation contains `states` of shape `[N, 6]` (XYZ position followed by linear velocity).

Rewards are the negative absolute height error. Reward, termination and truncation arrays have shape `[N, K]`. With auto-reset enabled, truncated worlds reset at the end of the chunk and the last info entry carries their pre-reset observations and a boolean mask.

## Run with RLinf

Use Python 3.12 on Linux or WSL2. From the RLinf-Hub root, install the pinned RLinf checkout and the evaluation dependencies.

On NVIDIA hosts, install the CUDA build of PyTorch for RLinf's NCCL transport, including for the CPU simulation recipe.

```shell
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
```

Install RLinf and Newton in that Python environment.

```shell
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 28dea4ba95a40111eb9e2c227d86fb63d329d083
python -m pip install -e ../RLinf gymnasium imageio regex
python -m pip install -r envs/newton/requirements.txt
```

Launch the single-node evaluation on CPU or CUDA. The evaluation uses three fixed action chunks per world and a six-step episode to exercise truncation inside the second chunk.

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip env.eval.device=cuda
```

Two Ray actors exchange fixed XYZ actions and observations over RLinf channels. Look for `Newton EnvWorker round trip passed` after the launcher checks the observations before and after reset and the reported episode lengths.

## Run a short PPO check

In the same RLinf Python environment, launch the PPO smoke test from the RLinf-Hub root. The commands run one or 12 updates on the default CUDA scene.

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke ppo.updates=12
```

The recipe uses four sphere worlds, 24 steps per world, and policy seed 7. RLinf's training EnvWorker returns Newton rewards over its channels.

A small PyTorch actor-critic uses RLinf's GAE and clipped PPO loss for one CPU Adam step per rollout. Successive rollouts use the updated policy and retain Adam's state.

The launcher prints `Newton PPO update passed` after it confirms finite loss and gradients and a parameter change in both the actor and critic heads.

## Verification

From the RLinf-Hub root, run the CPU contract tests for Hydra configuration, ground contact, world isolation, selective reset, chunk boundaries and input validation.

```shell
python -m pip install pytest
python -m pytest -q envs/newton/tests
```

On Windows with Python 3.12, pytest reports `6 passed, 1 skipped` with CUDA parity disabled. The standalone `smoke` command passed with 4 CPU worlds and 32 CUDA worlds on an NVIDIA GeForce RTX 5070 Ti.

Both `worker_roundtrip` commands passed on Ubuntu 24.04 under WSL2, with RLinf v0.4.0 at the commit above, Ray 2.60.1 and PyTorch 2.11.0+cu128. Each run completed three action/observation exchanges with four worlds and verified four pre-reset terminal observations and resets. The CUDA run used the RTX 5070 Ti.

The 12-update PPO check passed in the same WSL2 environment. Adam advanced from step 1 to 12 using 1,152 Newton transitions. Across the 12 updates, mean reward per environment step ranged from `-0.077997` to `-0.072447`, total loss from `0.323691` to `0.377660`, and gradient norm before clipping from `1.656645` to `2.276661`. Both output heads changed on every step.

Run the full suite with CUDA parity enabled. The replay test compares the adapter against native Newton on each device over 96 controlled steps, including ground contact, with an absolute tolerance of `1e-6` for position and linear velocity.

```shell
NEWTON_TEST_CUDA=1 python -m pytest -q envs/newton/tests
```

Both devices passed the replay test under WSL2. The full suite passed all seven cases with CUDA parity enabled.

To measure CUDA adapter throughput, run three trials per batch size in fresh processes. The results below use the RTX 5070 Ti under WSL2. Throughput includes observation readback and uses the median across trials. Memory is the highest peak reported by Warp's CUDA allocation pool across the three trials.

```shell
for count in 32 128 512; do
  for trial in 1 2 3; do
    python -m envs.newton.newton_env.benchmark --num-envs "$count" --warmup 30 --steps 300
  done
done
```

| CUDA worlds | Median world-steps/s | Peak Warp pool (MiB) |
| ---: | ---: | ---: |
| 32 | 24,747 | 0.167 |
| 128 | 97,778 | 0.392 |
| 512 | 392,241 | 1.436 |

The verification covers the sphere scene and a single-seed PPO run. Longer training and robot tasks are outside this check.
