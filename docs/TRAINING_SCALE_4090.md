# 训练规模规划（RTX 4090 主机）

> 目标定位：**能跑通 World Models baseline 全流程，得到"能开车"的效果即可**，不追求复现论文 906 分。
> 硬件前提：单张 RTX 4090（24 GB）、足够磁盘空间、Python 3.9 环境。

---

## 1. 先搞清楚瓶颈在哪

很多人以为世界模型训练慢是因为 GPU 不够，**实际不是**。这套 baseline 有三个阶段，瓶颈完全不同：

| 阶段 | 主要开销 | 瓶颈类型 | 4090 有用吗 |
| --- | --- | --- | --- |
| 数据采集 | Box2D 物理仿真 + pyglet 渲染 | **CPU 单核** | ❌ 完全用不上 |
| 训练 V（VAE） | 卷积前反向传播 | **GPU** | ✅ 非常有用 |
| 训练 M（MDN-RNN） | LSTM + 每批数据过一次 V 编码 | **GPU + 磁盘 I/O** | ✅ 有用 |
| 训练 C（控制器） | 真实跑游戏 rollout | **CPU 多核** | ❌ 几乎用不上 |

**结论：4090 只能加速 V 和 M 两个阶段，而这两个阶段加起来只要 1~2 小时。真正耗时的是采集和控制器训练，都在 CPU 上。**

---

## 2. 实测基准（供校准）

在 RTX 4060 Laptop 上实测（batch 32 / 64×64×3）：

```
VAE    8.0 ms/batch  →  4,002 帧/秒
MDRNN  5.9 ms/batch  → 87,094 帧/秒
```

按 4090 约为 3.5× 保守估算：

```
VAE    ≈ 14,000 帧/秒
MDRNN  ≈ 300,000 帧/秒
```

---

## 3. 三档规模方案

一局约 1000 帧，每局 npz 文件约 12 MB（64×64×3）。

| 规模 | 局数 | 总帧数 | 磁盘 | 适用场景 |
| --- | --- | --- | --- | --- |
| **A. 快速验证** | 100 | 10 万 | 1.2 GB | 确认代码能跑通，看 VAE 重建有没有形状 |
| **B. 正式基线**（推荐） | 1,500 | 150 万 | 18 GB | 得到可用的 baseline，后续做改进对比 |
| **C. 接近论文** | 3,000 | 300 万 | 37 GB | 想尽量贴近论文效果 |
| 论文原始 | 10,000 | 1000 万 | 123 GB | 不推荐，时间成本过高 |

### 推荐：方案 B（1,500 局）

理由：

- VAE 在 1,500 局上能学到不错的重建（足够辨认赛道和车）
- 控制器训练时间可控
- 磁盘占用合理，方便多次重跑和消融实验

---

## 4. 分阶段时间预算（方案 B，4090）

### 4.1 数据采集 —— 约 25 分钟

**这是纯 CPU 任务。** 单进程约 30 秒/局：

```
1,500 局 ÷ 16 进程 × 30 秒 ≈ 47 分钟
```

用 20 进程可压到 **约 38 分钟**；如果 CPU 核心少，会相应变长。

**建议进程数 = CPU 物理核心数**（不是逻辑线程数），留 1~2 个核给系统。

---

### 4.2 训练 VAE —— 约 30~50 分钟

**默认配置**（`trainvae.py` 内置）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--batch-size` | 32 | 一般不用改 |
| `--epochs` | 1000 | **实际会 early stop，通常 30~60 轮就停** |
| early stop patience | 30 | 内置 |

**时间估算：**

```
150 万帧 × 20 epoch ÷ 14,000 帧/秒 ≈ 36 分钟
```

**为什么 early stop 会先触发：** 数据量较小时，VAE 在 30 轮左右就基本收敛，继续训练只会过拟合。

---

### 4.3 训练 MDN-RNN —— 约 1~1.5 小时

**默认配置**（`trainmdrnn.py` 内置常量）：

| 参数 | 值 | 位置 |
| --- | --- | --- |
| `BSIZE` | 16 | 第 34 行 |
| `SEQ_LEN` | 32 | 第 35 行 |
| `epochs` | 30 | 第 36 行 |
| early stop patience | 30 | 内置 |

**时间估算（两笔开销叠加）：**

```
① 冻结的 V 编码每批数据：150 万帧 × 30 epoch ÷ 14,000 ≈ 54 分钟
② LSTM 前反向：      150 万帧 × 30 epoch ÷ 300,000 ≈ 3 分钟
③ 磁盘读取 npz：      取决于磁盘速度，约 10~20 分钟

合计 ≈ 70~90 分钟
```

> ⚠️ **注意**：这里的 `epochs = 30` 是硬编码常量，不是命令行参数。想改要直接改文件。

---

### 4.4 训练控制器 —— 约 3~6 小时（**最耗时**）

**这一步完全在 CPU 上跑真实游戏**，4090 帮不上忙。

**参考实现的默认行为：**

| 参数 | 命令行 | 建议值 |
| --- | --- | --- |
| `--pop-size` | 种群大小 | 32（论文是 64，减半省时间） |
| `--n-samples` | 每个候选评估局数 | 8（论文是 16） |
| `--max-workers` | 并行进程数 | **= CPU 核心数**，不要超过 |
| `--target-return` | 达标即停 | 400~500（论文是 950，你不必追） |

**时间估算：**

```
每代：pop_size × n_samples = 32 × 8 = 256 局
每局：约 30~60 秒（取决于控制器水平，开得越久越慢）

400 代 × 256 局 × 40 秒 ÷ 16 并发 ≈ 7 小时
```

**关键优化点：**

1. **`--max-workers` 是唯一有效的加速手段**，直接决定并发度
2. **每 25 代存一次 checkpoint** 到 `logdir/ctrl/best.tar`
3. **中断后可直接重跑同一条命令**，会自动 load 上次最好的控制器继续

---

### 4.5 汇总

| 阶段 | 4090 耗时 | 瓶颈 |
| --- | --- | --- |
| 环境搭建 + 验证 | 30 分钟 | — |
| 数据采集（1,500 局） | **40 分钟** | CPU 多核 |
| 训练 VAE | **40 分钟** | GPU |
| 训练 MDN-RNN | **90 分钟** | GPU + 磁盘 |
| 训练控制器 | **3~7 小时** | CPU 多核 |
| 测试评估 | 15 分钟 | CPU |
| **合计** | **约 6~10 小时** | |

**建议拆成两天：第一天采集 + V + M（约 3 小时），第二天控制器（挂机跑）。**

---

## 5. 4090 环境搭建

> ⚠️ **4090 是 Ada 架构（sm_89），需要 CUDA 11.8 或更高。** 老的 cu113 版本 torch 跑不了。

### 5.1 创建干净环境

```powershell
conda create -n worldmodels python=3.9 -y
conda activate worldmodels
```

### 5.2 安装 PyTorch（必须 cu118+）

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

验证：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 5.3 安装其余依赖

```powershell
pip install "gym==0.21.0" "Box2D==2.3.10" "pyglet==1.5.27" swig cma tqdm
```

> ⚠️ **`gym==0.21.0` 在 pip ≥ 24.1 上会报 "invalid metadata" 装不上。**
> 两个解法：
> - `pip install "pip<24.1"` 后再装
> - 或从已有环境复制 `gym` / `Box2D` / `pyglet` / `cloudpickle` 到新环境的 `site-packages`

### 5.4 验证 CarRacing 能跑

```powershell
$env:SDL_VIDEODRIVER="dummy"
python -c "import gym, gym.envs.box2d; e=gym.make('CarRacing-v0'); o=e.reset(); print(o.shape, o.dtype)"
```

期望输出：`(96, 96, 3) uint8`

---

## 6. 完整执行流程

以下命令在 `baseline/` 目录下执行。先设好两个环境变量：

```powershell
$py = "python"                      # 或 conda 环境里的绝对路径
$env:SDL_VIDEODRIVER = "dummy"      # Windows 无头渲染
$env:PYTHONUNBUFFERED = "1"         # 让日志实时输出
```

### 步骤 0：小规模验证（**必做，10 分钟**）

先跑 50 局 + 3 epoch，确认整条链路没问题再放大。

```powershell
# 建目录
New-Item -ItemType Directory -Force -Path "datasets\carracing\thread_0" | Out-Null

# 采 50 局
& $py -m data.carracing --dir "datasets\carracing\thread_0" --rollouts 50 --policy brown

# 训 3 epoch VAE，看能否下降
& $py trainvae.py --logdir exp_debug --epochs 3
```

**验收标准：**

- `exp_debug/vae/samples/sample_*.png` 里能看出赛道和车的**大致形状**
- loss 从 ~2000 明显下降

**如果 samples 全是模糊色块 → 停下排查，不要继续。**

> 💡 步骤 0 跑完记得删掉 `exp_debug` 和 `datasets`，避免污染正式训练。

---

### 步骤 1：数据采集（1,500 局）

```powershell
# 建 16 个线程目录
1..16 | ForEach-Object { New-Item -ItemType Directory -Force -Path "datasets\carracing\thread_$_" | Out-Null }

# 开 16 个进程，各采 94 局
1..16 | ForEach-Object {
    $i = $_
    Start-Process -NoNewWindow $py -ArgumentList @(
        "-m","data.carracing",
        "--dir","datasets\carracing\thread_$i",
        "--rollouts","94",
        "--policy","brown"
    )
}
```

**进度检查：**

```powershell
(Get-ChildItem "datasets\carracing\thread_*" -Filter *.npz).Count
```

**采完后的质量检查：**

```powershell
& $py -c @"
import numpy as np, glob
files = glob.glob('datasets/carracing/thread_*/*.npz')
rets = [np.load(f)['rewards'].sum() for f in files]
print('episodes:', len(files))
print('mean return: %.1f' % np.mean(rets))
print('min/max: %.1f / %.1f' % (np.min(rets), np.max(rets)))
"@
```

**健康范围**：平均回报 **-120 ~ +50**（随机策略开得很差是正常的）。如果全是一个值，说明采集卡住了。

---

### 步骤 2：训练 VAE

```powershell
& $py -u trainvae.py --logdir exp1
```

**监控指标：**

| 指标 | 起点 | 健康终点 |
| --- | --- | --- |
| `Average loss` | ~2000 | **~100~200** |
| 下降速度 | — | 前 5 轮降最快 |

**关键产出**：`exp1/vae/samples/sample_*.png`，每轮存一张从随机 z 解码的图。**这张图能看出赛道结构就说明 VAE 学到了。**

---

### 步骤 3：训练 MDN-RNN

```powershell
& $py -u trainmdrnn.py --logdir exp1
```

**监控指标（非常重要）：**

| 指标 | 起点 | 健康终点 | 含义 |
| --- | --- | --- | --- |
| `gmm` | **≈45** | **30~35** | 预测下一帧的能力 |
| `bce` | ~0.7 | 0.1~0.3 | 预测"会不会死" |
| `loss` | ~1.4 | **~1.0** | 总损失 |

**关键判据**：`gmm` 起点必须是 **45 左右**（32 维标准正态的熵 `0.5·32·log(2π) + 16 ≈ 45.4`）。

- 如果从 0 开始 → 数据有问题
- 如果是几万 → `latent_next_obs` 有 bug
- 如果卡在 45 不降 → M 完全没学到东西，检查 VAE 是否训练成功

---

### 步骤 4：训练控制器

```powershell
& $py -u traincontroller.py `
    --logdir exp1 `
    --pop-size 32 `
    --n-samples 8 `
    --max-workers 16 `
    --target-return 450 `
    --display
```

**参数含义：**

| 参数 | 作用 | 调整方向 |
| --- | --- | --- |
| `--pop-size` | 每代采样多少候选 | ↓ 省时间，↑ 效果好 |
| `--n-samples` | 每个候选跑几局取平均 | ↓ 噪声大，↑ 更稳 |
| `--max-workers` | 并行进程数 | **= CPU 核心数，这是唯一有效的加速** |
| `--target-return` | 达到即停止 | 设低一点可以早收工 |

**预期分数曲线：**

| 代数 | 典型分数 |
| --- | --- |
| 0~50 | 0~50（瞎开） |
| 100 | 100~200 |
| 200 | 200~400 |
| 400 | **400~600** |

**断点续跑**：直接重跑同一条命令即可，脚本会自动从 `exp1/ctrl/best.tar` 加载最好的控制器。

---

### 步骤 5：测试

```powershell
& $py -u test_controller.py --logdir exp1
```

---

## 7. 大陆环境下常见坑

### 坑 1：`traincontroller.py` 在 Windows 上无限递归

**现象**：一启动就疯狂创建 python 进程，机器卡死。

**原因**：原代码没有 `if __name__ == '__main__'` 保护。Windows 用 `spawn` 启动子进程，会重新 import 主模块，导致无限递归。

**状态**：**本仓库已修复**（`baseline/traincontroller.py`）。

---

### 坑 2：`data/generation_script.py` 用了 `xvfb-run`

```python
cmd = ['xvfb-run', '-s', '"-screen 0 1400x900x24"']   # Linux only
```

**Windows 上不可用。** 改用本文档步骤 1 的多进程方案（直接调用 `data.carracing`）。

---

### 坑 3：数据少于 600 局时训练集为空

**原因**：原版 `data/loaders.py` 硬编码"最后 600 个文件当测试集"。

**状态**：**本仓库已修复**为 `min(600, 20%)`，行为与论文一致且支持小数据集。

---

### 坑 4：显存溢出

控制器训练时每个 worker 都加载一份 VAE + MDRNN：

```
每 worker ≈ 100 MB
20 workers ≈ 2 GB
```

**4090 有 24 GB，不会溢出。** 但如果同时跑别的任务要注意。    

---

### 坑 5：训练日志不实时输出

**现象**：命令跑了几分钟没有任何输出。

**原因**：Python 的 stdout 在重定向时是块缓冲的。

**解法**：加 `-u` 参数（`python -u trainvae.py ...`），或设 `$env:PYTHONUNBUFFERED="1"`。

---

## 8. 参数速查表

### 想改代码里的常量

| 参数 | 值 | 文件 | 行号 |
| --- | --- | --- | --- |
| `BSIZE`（M 训练的批大小） | 16 | `trainmdrnn.py` | 34 |
| `SEQ_LEN`（序列长度） | 32 | `trainmdrnn.py` | 35 |
| `epochs`（M 的轮数） | 30 | `trainmdrnn.py` | 36 |
| `time_limit`（每局步数上限） | 1000 | `traincontroller.py` | 43 |
| `log_step`（每几代评估一次） | 3 | `traincontroller.py` | 165 |
| `LSIZE`（latent 维度） | 32 | `utils/misc.py` | 15 |
| `RSIZE`（LSTM 隐藏层） | 256 | `utils/misc.py` | 15 |
| `RED_SIZE`（渲染尺寸） | 64 | `utils/misc.py` | 15 |

> ⚠️ **改 `LSIZE` 会连锁影响：** VAE 输出维度、MDRNN 输入输出维度、控制器输入维度。全部由 `utils/misc.py` 的常量统一控制，改一处即可。但**已训练的模型不能混用不同 LSIZE**。

### 命令行参数

```powershell
# VAE
trainvae.py --logdir DIR [--batch-size 32] [--epochs 1000] [--noreload] [--nosamples]

# MDN-RNN
trainmdrnn.py --logdir DIR [--noreload] [--include_reward]

# 控制器
traincontroller.py --logdir DIR --n-samples N --pop-size N --target-return R [--max-workers N] [--display]
```

**`--noreload` 的含义**：默认会从 `logdir` 加载已有 checkpoint 继续训练。想**从头重训**就加这个参数。

**`--include_reward` 的含义**：给 M 加一个 reward 预测头。**CarRacing 上建议不要开**——因为 99.4% 的步 reward 都是 -0.1，模型会学到一个"永远预测 -0.1"的平凡解，反而污染训练信号。这个参数是给 VizDoom 实验预留的。

---

## 9. 常见问题排查

### Q1：VAE 的 samples 全是模糊色块

**排查顺序：**

1. 数据量是否太少（< 200 局）→ 增加数据
2. 数据是否全是撞墙画面 → 检查采集时的 mean return
3. 学习率是否过大（默认 1e-3，Adam）→ 试 3e-4

### Q2：`gmm` loss 卡在 45 不降

**这说明 M 完全没学到东西。**

1. 先确认 VAE 训练成功（看 samples 图）
2. 检查 `latent_next_obs` 是否真的是"下一帧"（不应和 `latent_obs` 相同）
3. 数据量是否太少

### Q3：控制器训练 200 代还是 0 分

**检查：**

1. `exp1/tmp/*.err` 里有没有报错
2. `--max-workers` 是否设太大导致进程崩溃
3. VAE latent 是否真的包含有用信息（看 samples）

### Q4：报错 `Either vae or mdrnn is untrained`

**原因**：`traincontroller.py` 需要 `exp1/vae/best.tar` 和 `exp1/mdrnn/best.tar`。

**解法**：先完整跑完步骤 2 和步骤 3。

### Q5：训练中断了怎么办

| 阶段 | 恢复方式 |
| --- | --- |
| VAE | 重跑 `trainvae.py --logdir exp1`，自动从 `best.tar` 续训 |
| MDN-RNN | 重跑 `trainmdrnn.py --logdir exp1`，同上 |
| 控制器 | 重跑同一条命令，自动从 `ctrl/best.tar` 续训 |
| 数据采集 | 已采的 npz 保留，只需补采缺的局数到新目录 |

想要**从头重训**，加 `--noreload`，或换一个新的 `--logdir`。

---

## 10. 一句话总结

> **4090 上这套 baseline 的合理规模是 1,500 局数据，总耗时 6~10 小时。**
>
> **其中真正用到 GPU 的只有 2 小时左右，剩下全在等 CPU 跑游戏。**
>
> **所以：4090 够用但不算瓶颈；真正要提高效率，应该优化 `--max-workers` 和减少控制器训练的代数。**
