# 纯中文无 Embedding 原生全双工多模态模块

MJA4 同时接收战场观测和分段的中文 UTF-8 文本，持续更新动作、话轮与解说状态。玩家插话时，输入可以先到达半个汉字，待字节完整后再推进意图。输出为中文文本。当前演示通过共享队列只读战局，不控制 V2 的命令，也不包含语音合成或外部语言模型服务。

## 使用已发布的权重

从仓库根目录执行。默认路径是 `coh2_native_multimodal/verified/phase3/unified_duplex.mja`，也可用环境变量直接指向已校验的权重。

```powershell
$env:HF_HUB_DISABLE_XET = "1"
hf download rrnadesu/company-of-bots-2 --include "best/*" "native_multimodal/*" "MANIFEST.json" --local-dir weights
$env:COH2_DUPLEX_WEIGHTS = (Resolve-Path weights\best\unified_duplex.mja).Path
python -B coh2_native_gym\hook\unified_1v1_v2\realtime_demo.py --dry-run --faction soviet --no-sound --no-save-replay
```

检查 `duplex.load_verified=true`。`inference.pt` 为种子 42 对应的离线 PyTorch 参数。`metrics.json` 是第三阶段原始复核记录，保留当时的来源摘要和两种子对照。

## 数据与推理

- [architecture.json](architecture.json) 定义隐状态、潜变量、专家数、话轮状态、种子和五个拟合阶段的步数与学习率。固定布局需与 C 结构体一致。
- [stream.py](stream.py) 将中文三字节编码展开为位平面及其交互特征，不查词表。[duplex.py](duplex.py) 和 [events.py](events.py) 定义连续状态与输入、动作、输出三个独立时钟。
- [mja_duplex.h](c_runtime/mja_duplex.h) 在加载时检查格式、张量长度、有限值、校验和与文件末尾。每条流维护独立状态，逐事件推理在 C 中执行。[duplex_live.c](../coh2_native_gym/duplex_live.c) 连接共享队列。
- [native_duplex.py](native_duplex.py) 提供 MJA4 导出及 C11、C++17 对齐。`python -B -m pytest -q coh2_native_multimodal` 使用合成输入检查梯度、输入回滚、损坏权重和跨语言一致性，不读取本机游戏日志。

## 训练和复核范围

旧主干导入与样本构造见 `legacy.py`、`data.py`、`trajectory.py`。`fit_stream.py` 训练流式基线，`polish.py` 提供校准，`fit_duplex.py` 依次优化感知、增益、话轮、解说和口语稳定性。拟合使用 PyTorch，原生运行时只需 MJA4 文件和动态库。

历史拟合依赖 `episodes.json` 所列的本地轨迹、旧主干及第二阶段基线。这些输入未随精简包分发，因此仅凭公开包不能完整重放原始拟合。原始复核使用 5 局、21,456 个窗口。两种子在 21,276 个完整标签窗口上的直接联合准确率均值为 63.80%。复核集参与过校准诊断，结果仅用于离线回归。不要将该数字换算成模型对战 AI 的胜率。
