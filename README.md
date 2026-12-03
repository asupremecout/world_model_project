# World Models 复现与 Transformer 动态模型替换

这是我在 CarRacing-v0 上复现 World Models（Ha & Schmidhuber, 2018）的代码，以及在同一个系统里把 LSTM 动态模型换成 Transformer 的对照实验。配套的技术报告和调研报告在另一份文档里，这里只放代码和跑法。

## 做出来的结果

| | 分数（20 条赛道，seed=0） |
|---|---|
| Baseline（LSTM 动态模型） | 698.2 ± 226.1 |
| Transformer 动态模型 | 689.1 ± 174.3 |

另外有一组 Dream Environment 的实验（在学到的模型里训控制器），五轮全部没能迁移到真实环境，过程和诊断写在第 5 章。代码在 `traincontroller_dream.py` 和 `check_reward_pred.py`，结论是失败。

## 环境

Python 3.9，单卡 RTX 4090D（24G）。主要依赖见 `requirements.txt`。

`gym==0.21.0` 用现在的 pip 直接装会失败，得先把 pip 和 setuptools 降下来：

```bash
pip install "pip==23.3.2" "setuptools==59.5.0"
pip install --no-build-isolation --no-deps "gym==0.21.0"
pip install -r requirements.txt
```

不要在 Python 3.11 上试，Box2D 没有对应轮子，我在这一步浪费了半天。

Windows 上跑训练脚本要加 `--num-workers 0`。DataLoader 用 spawn 起子进程时会重新 import 主模块，worker 数大于 0 会卡死。

## 跑一遍

```bash
# 1. 采数据，1504 局大概 6 分钟
python -m data.carracing --dir datasets/carracing/thread_1 --rollouts 94 --policy brown

# 2. 训练 VAE
python trainvae.py --logdir exp1 --data datasets/carracing

# 3. 训练动态模型，二选一
python trainmdrnn.py          --logdir exp1 --data datasets/carracing
python trainmdntransformer.py --logdir exp1 --data datasets/random_only

# 4. 用 CMA-ES 训控制器，--world-model 决定配哪个动态模型
python traincontroller.py --logdir exp1 --world-model mdrnn \
    --pop-size 32 --n-samples 8 --max-workers 16 --target-return 700

# 5. 评估，换 --world-model 就能评另一种
python eval_transfer.py --logdir exp1 --world-model mdrnn --n 20 --seed 0
```

`--target-return 700` 是 CMA-ES 的停止条件，到 700 就停，所以跑出来的分数是"到线成绩"，不是这套系统的上限。

所有产物都写在 `--logdir` 下面：

```
exp1/
  vae/best.tar               VAE
  mdrnn/best.tar             LSTM 动态模型
  mdrnn_transformer/best.tar Transformer 动态模型
  ctrl/best.tar              LSTM 那边的控制器
  ctrl_transformer/best.tar  Transformer 那边的控制器
  tmp*/                      多进程 rollout 的临时输出
```

checkpoint 里存了 `arch` 和 `config`，加载的时候不用在代码里写死维度，换配置也不会读错。

## 代码在哪

| 文件 | 作用 |
|---|---|
| `models/vae.py` | V：编码器/解码器，64×64×3 → 32 维 |
| `models/mdrnn.py` | M：LSTM + 高斯混合，含 `gmm_loss` |
| `models/transformer_dynamics.py` | M：因果 Transformer，256 维 belief，辅助预测头 |
| `models/controller.py` | C：线性层，288 → 3，867 个参数 |
| `utils/world_model.py` | `LatentDynamics`，把两种动态模型包成同一套 `step` 接口 |
| `utils/misc.py` | 环境尺寸、transform、真实环境 rollout、参数打平/还原 |
| `data/carracing.py` | 采随机数据 |
| `collect_expert_data.py` | 用训好的控制器采专家数据（用来修奖励模型） |
| `trainvae.py` / `trainmdrnn.py` / `trainmdntransformer.py` | 三个模块的训练脚本 |
| `traincontroller.py` | 真实环境里用 CMA-ES 训控制器 |
| `traincontroller_dream.py` | 在梦境里用 CMA-ES 训控制器 |
| `check_reward_pred.py` | teacher forcing 检查奖励头：相关系数、tile 步预测、和常数基线的 MSE |
| `eval_dynamics.py` | 一步/多步 latent 预测误差 |
| `eval_transfer.py` | 真实环境跑控制器，两种架构用同一组赛道 |
| `tests/` | 单元测试，数据管线、env、GMM loss、Transformer、LatentDynamics |
| `tools/smoke_test_transformer.py` | 用合成数据把两种动态模型各训几步，确认能跑 |

`eval_transfer.py` 里赛道是按 `seed + k` 固定住的，所以第 k 条赛道对两种架构是同一条；换 `--seed` 之后的数不能直接比。

## 已知的问题

- 所有评估都是单 seed。698 和 689 差 9 分，小于赛道之间的波动，所以只能说持平，不能说谁更好。
- Transformer 比 LSTM 多了一个辅助预测损失（`--aux-weight`，默认 0.1），严格说不算单纯的结构替换。要去掉这个损失做消融，改 `--aux-weight 0` 就行，我没跑。
- 参数量不对等：LSTM 版 422K，Transformer 版约 1.02M。控制器那边是一样的（都是 867），动态模型这边没对齐。
- Dream 那部分代码能跑，但没跑通。五轮的配置和结果在报告第 5 章。
- `data/carracing.py` 是从上游仓库直接拿的，里面调了 `viewer.window.dispatch_events()`，是 xvfb 下的写法。我实际采数据用的是去掉渲染的改法，那份没留，所以这个脚本在 Windows 上不保证能直接用。
- 没有 CI。

## 来源

Baseline 的结构（VAE + MDN-RNN + CMA-ES 控制器）来自 [ctallec/world-models](https://github.com/ctallec/world-models)，MIT 协议，`LICENSE.md` 是原仓库的。我改了环境尺寸、数据管线和多进程相关的部分，Transformer 动态模型、`LatentDynamics` 那层封装、评估脚本是我自己写的。
