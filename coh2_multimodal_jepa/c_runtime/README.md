# 第三阶段 C11 与 C++17 流式接口

[mja_duplex.h](mja_duplex.h) · [MJA4 权重](../verified/phase3/unified_duplex.mja) · [完整事件循环演示](../shadow_duplex.py) · [对齐与计时](../verified/phase3/metrics.json)

先包含 `mja_duplex.h`。它复用原冻结作战模型和 MJA3 的数学函数，启用分组累加。只在离线测试目录编译，使用 `-std=c11` 或 `-std=c++17`、`-O3 -ffp-contract=off`，避免快速浮点重排。测试导出函数在 [duplex_probe.c](duplex_probe.c)，实际调用只需头文件。

```c
#include "mja_duplex.h"

static MjaDuplexNet weights;
static MjaDuplex squad;

int open_stream(const char *path) {
    return mja_duplex_load(path, &weights) &&
           mja_duplex_init(&squad, &weights, NULL);
}

int observation(const M3Input *obs, MjaAction *a) {
    if (!mja_duplex_push_obs(&squad, obs)) return 0;
    *a = mja_duplex_step_action(&squad);
    return 1;
}

int received(const uint8_t *p, size_t n, float elapsed, int last, MjaAction *a) {
    if (!mja_duplex_push_utf8_chunk(&squad, p, n, elapsed, last)) return 0;
    *a = mja_duplex_step_action(&squad);
    return 1;
}

size_t text_tick(uint8_t out[3], MjaDuplexState *status) {
    size_t bytes = mja_duplex_poll_text_chunk(&squad, out, 3);
    *status = mja_duplex_get_state(&squad);
    return bytes;
}
```

### 调度和内存

- **每个小队由一个事件循环持有。** 任何事件结束即可读取动作，同一个小队的状态不可由多个线程同时写读。线程间可以只读共享已成功加载的权重，不得原地热加载。若输入由其他线程生产，交给持有者按时间处理，优先游戏观测，解说只轮询一个字符后就交回调度。单事件内无堆分配、锁或等待。这里没有操作系统硬实时调度保证。
- `MjaDuplexNet` 占 2,381,960 字节，每小队 `MjaDuplex` 占 12,736 字节，输入 2,540 字节，状态摘要 28 字节，动作 12 字节。均为本机实测结构大小，不含临时栈和调用方缓冲。用全新实例加载小端单精度文件，检查阵营、参数个数、完整长度、有限值及 FNV-1a 校验。文件头长 20 字节，依次为 MJA4、阵营 0、原权重长度、扩展长度、校验值。核心数组之后为 3×65 增益、32×182 与 5×33 控制层。权重文件不含训练目标副本。
- 初始化的第三个参数是可选 50 维上一动作。首次观测前读取返回三项负一。输入布局复用下文 `M3Input`，正 `dt` 是游戏帧间隔。先填合法掩码、当前候选和入帧记忆。无点位时清空点位掩码并设置 `point_order=-1`。改令后微操不符时点位也为负一。不要把这个槽号当作已在游戏里选中的地点。
- 块长上限 96 字节，单句上限 1,024 个字符。可以在任何字节切开。支持汉字、表意标点和常用全角标点。最后一块设 `last=1`，也可用空块结束已有完整字符的输入。无效块返回零，保留之前状态。输入间隔可为零。中途输入会更新连续听取态，在结束标记到达时形成战术改令。
- `status.mode` 的 0 至 4 对应静默、开口、续说、让话和转向确认。`epoch` 是起句代次，`yielded` 累计让话次数，`cursor` 按字符计数。新输入恰好是完整句时，一次调用可能先让话再转向，检查累计值和代次即可观察。切换代次后清空调用方尚未展示的旧片段。
- 轮询返回零或三个字节，无结尾零。容量不足三字节时不改变状态。不需要文字时可不轮询。前缀只保证字符完整，可在词中间截断。最低置信边距保留在会话内作事后质量统计，已发布的前缀无法用未来置信度追溯过滤。

---

# 第二阶段 C11 与 C++17 接口

原版头文件 [mj.h](mj.h) 和[历史调用示例](V1.md) 继续服务 MJA1、MJA2。第二阶段使用 [mj3.h](mj3.h) 以及 [MJA3 权重](../verified/phase2/unified.mja)。三个版本的结构体不能互换。头文件只读包含仓库原作战模型定义，不链接运行桥。测试库 [stream_probe.c](stream_probe.c) 仅为单线程数值与计时检查使用。

## 加载和调用

文件从 20 字节小端头开始，依次是 MJA3、阵营 0、原参数 97,961、新载荷 491,340 和 FNV-1a 校验值。校验覆盖头的前 16 字节以及完整载荷。先存原参数，再按 M3Weights 的声明顺序存行主序单精度矩阵与偏置。新载荷前 416 个数为训练集的中心和逆尺度，其余 490,924 个数为学习参数。加载时检查类型、长度、阵营、有限性和校验，失败后丢弃临时实例。只加载可信来源的权重。使用独立的大块存储，不在小栈上放置整个网络。

```c
#include "mj3.h"

static M3Net net;

int initialize(const char *path) {
    return m3_load(path, &net);
}

/* Input point candidates must match r.micro, or remain unavailable. */
int decide(M3Input *in, M3Memory *memory, const uint8_t *message,
           size_t bytes, uint8_t text[60], size_t *length, int choice[3]) {
    M3Result r;
    if (!m3_begin(&net, in, memory, message, bytes, NULL, &r)) return 0;
    m3_finish(&net, in, memory, &r);
    choice[0] = r.macro;
    choice[1] = r.micro;
    choice[2] = r.point;
    float margin;
    *length = m3_say(&net.w, &r.after, text, 60, NULL, &margin);
    return margin >= 2.0f ? 2 : 1;
}
```

- 示例返回零代表输入或加载错误，返回一代表已完成动作，返回二代表还建议展示文字。长度为原始字节数，无尾部零。无需文字时省去 m3_say，保留 m3_finish。全角中文按三字节一组输入，字节数不能超过 65,535。无事件传空指针和零字节。显式目标为 64 维绝对潜变量，与新消息互斥。
- 每局每个小队新建并清零 M3Memory。可按已知上步实际动作初始化 prev。帧间继续使用同一对象。m3_begin 会更新慢意图，每帧只能执行一次。先验证正时间步、合法掩码和全部外部数值。原宏观及小队记忆填入更新前的 hm 和 hs。示例按日志重放，每次调用内部计算原更新，勿叠加调用引擎中的同一次更新。
- M3Input 的 mbias、sbias、mmask、smask 和 gmask 依次为宏观与小队偏置、两个合法掩码和门掩码。掩码按槽用浮点零或一。未使用的点位槽全部清零，候选来源 point_order 不可用时设为负一。m3_begin 先输出宏观与小队分数，点位列表可在它返回后按 r.micro 新建，再调用 m3_finish。点位特征和基础分按原接口提供，无需另加冻结残差。正温度不改变贪心排序。
- 应用若做跨队聚合或另行采样，用最终选择重建 prev 并调用 m3_commit 写回，解说从这一状态读取。离线首选只代表意图，不能把它记成已生效动作。多队宏观聚合、储蓄门改变候选、玩家打断和真实帧预算仍需影子验证。
- 测试覆盖 64 条四帧轨迹和 64 个显式目标，比较前后状态、慢意图、历史、策略、价值、预测、首字符分数、全句原始字节与门控。native_stream.py 以严格浮点选项在 outputs/phase2 内构建两种编译版本。基准排除权重加载和文件读取。进程结束即释放测试实例。
- 训练前与交付时观察到的桥接文件哈希不同。此次输入全部为固定清单里的 GYM2。接入新版本前先确认轨迹版本、奖励与采样语义，原更新器不能直接读取 MJA3。
