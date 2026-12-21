# World Models 复现与 Transformer 动态模型替换

在线演示：https://asupremecout.github.io/world_model_project/ （在浏览器里用训练好的模型逐帧生成驾驶画面，不需要安装）

CarRacing-v0 上 World Models（Ha & Schmidhuber, 2018）的复现，以及在同一套系统中将 LSTM 动态模型替换为 Transformer 的对照实验。技术报告与调研报告另行提交，本仓库包含代码与演示页。

## 结果

| 动态模型 | 20 条赛道平均分（seed=0） |
|---|---|
| LSTM（Baseline） | 698.2 ± 226.1 |
| Transformer | 750.3 ± 174.3 |

Dream Environment（在学到的模型中训练控制器）共进行五轮，均未迁移成功，过程与分析见技术报告第 5 章，对应代码为 `traincontroller_dream.py` 与 `check_reward_pred.py`。

## 环境

Python 3.9，单卡 RTX 4090D（24 GB）。依赖见 `requirements.txt`。

`gym==0.21.0` 的打包元数据较旧，新版 pip 与 setuptools 无法完成安装，需先降级：

```bash
pip install "pip==23.3.2" "setuptools==59.5.0"
pip install --no-build-isolation --no-deps "gym==0.21.0"
pip install -r requirements.txt
```

Python 3.11 下 Box2D 没有可用的预编译包，环境需建在 Python 3.9 上。

Windows 下训练脚本需指定 `--num-workers 0`。DataLoader 以 spawn 方式启动子进程时会重新导入主模块，worker 数大于 0 会导致挂起。

## 运行顺序

```bash
# 1. 采集数据，1504 局约 6 分钟
python -m data.carracing --dir datasets/carracing/thread_1 --rollouts 94 --policy brown

# 2. 训练 VAE
python trainvae.py --logdir exp1 --data datasets/carracing

# 3. 训练动态模型，二选一
python trainmdrnn.py          --logdir exp1 --data datasets/carracing
python trainmdntransformer.py --logdir exp1 --data datasets/random_only

# 4. 用 CMA-ES 训练控制器，--world-model 选择配对的动态模型
python traincontroller.py --logdir exp1 --world-model mdrnn \
    --pop-size 32 --n-samples 8 --max-workers 16 --target-return 700

# 5. 评估，切换 --world-model 可评估另一种
python eval_transfer.py --logdir exp1 --world-model mdrnn --n 20 --seed 0
```

`--target-return 700` 是 CMA-ES 的停止条件，达到即停止，因此最终分数是到达该阈值时的成绩，不代表系统的性能上限。

产物统一写入 `--logdir`：

```
exp1/
  vae/best.tar               VAE
  mdrnn/best.tar             LSTM 动态模型
  mdrnn_transformer/best.tar Transformer 动态模型
  ctrl/best.tar              LSTM 对应的控制器
  ctrl_transformer/best.tar  Transformer 对应的控制器
  tmp*/                      多进程 rollout 的临时输出
```

checkpoint 中保存 `arch` 与 `config`，加载时不需要在代码里写死维度。

## 代码结构

| 文件 | 作用 |
|---|---|
| `models/vae.py` | V：编码器与解码器，64×64×3 → 32 维 |
| `models/mdrnn.py` | M：LSTM + 高斯混合，含 `gmm_loss` |
| `models/transformer_dynamics.py` | M：因果 Transformer，256 维 belief，辅助预测头 |
| `models/controller.py` | C：线性层，288 → 3，867 个参数 |
| `utils/world_model.py` | `LatentDynamics`，将两种动态模型封装为同一套 `step` 接口 |
| `utils/misc.py` | 环境尺寸、transform、真实环境 rollout、参数打平与还原 |
| `data/carracing.py` | 采集随机数据 |
| `collect_expert_data.py` | 用已训练控制器采集专家数据 |
| `trainvae.py` / `trainmdrnn.py` / `trainmdntransformer.py` | 三个模块的训练脚本 |
| `traincontroller.py` | 真实环境中用 CMA-ES 训练控制器 |
| `traincontroller_dream.py` | 在梦境中用 CMA-ES 训练控制器 |
| `check_reward_pred.py` | teacher forcing 检查奖励头：相关系数、tile 步预测、相对常数基线的 MSE |
| `eval_dynamics.py` | 一步与多步 latent 预测误差 |
| `eval_transfer.py` | 真实环境评估控制器，两种架构使用同一组赛道 |
| `tests/` | 单元测试：数据管线、env、GMM loss、Transformer、LatentDynamics |
| `tools/smoke_test_transformer.py` | 用合成数据将两种动态模型各训练数步，用于连通性检查 |

`eval_transfer.py` 中赛道按 `seed + k` 固定，两种架构的第 k 条赛道相同；不同 `--seed` 的结果不可直接比较。

## 已知限制

- 全部评估为单 seed。20 条固定赛道平均分 Transformer 750.3、LSTM 698.2，高 52.1 分；单 seed 不能说明跨训练批次的稳定性。
- Transformer 额外使用辅助预测损失（`--aux-weight` 默认 0.1），不是单纯的结构替换；`--aux-weight 0` 的消融尚未执行。
- 参数量不对等：LSTM 动态模型 422K，Transformer 约 1.02M。控制器部分一致，均为 867。
- Dream 部分代码可运行，但未得到可迁移的控制器。
- `data/carracing.py` 沿用上游实现，调用 `viewer.window.dispatch_events()`，属于 xvfb 环境写法；实际采集使用的无渲染版本未包含在仓库中，该脚本在 Windows 下不保证可直接运行。
- 无 CI。

## 来源

Baseline 结构来自 [ctallec/world-models](https://github.com/ctallec/world-models)，MIT 协议，`LICENSE.md` 为原仓库文件。修改部分：环境尺寸、数据管线、多进程相关代码。新增部分：Transformer 动态模型、`LatentDynamics` 封装层、评估脚本、Dream 训练与诊断脚本。
