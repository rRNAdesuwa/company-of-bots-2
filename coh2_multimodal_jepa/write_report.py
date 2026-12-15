"""Render the validated offline results as a local Markdown report."""
import argparse
import json
from pathlib import Path
from replay import ROOT, PUB, sha


def report(r):
    lines=[]
    recorded=json.loads((PUB/'isolation.json').read_text(encoding='utf8'))
    put=lines.append
    def table(headers,rows):
        put("| "+" | ".join(headers)+" |")
        put("|"+"---|"*len(headers))
        for row in rows:
            put("| "+" | ".join(map(str,row))+" |")
        put("")
    def pc(v):
        return f"{v:.2%}"
    def pp(v):
        return f"{v*100:+.2f}"
    def num(v):
        return f"{v:.5f}"
    def seq(v):
        return "、".join(map(str,v))
    def prob(v):
        return "、".join(f"{x:.3f}" for x in v)

    put("""# 英雄连二统一中文多模态模型 · 第二阶段离线报告

**纯观测可以同时得到动作和中文解说。** 模型先给出动作，回写所选动作后再生成中文。外部反馈只需输入一次，后续使用按游戏时间衰减的意图。线上发令、游戏接收、动作生效、输赢都没有测试。本次没有采集 AI 示范，没有运行模型对战 AI 测试，也没有在线更新。

**结论是保留离线版本，先做影子回放。** 新增五局复核上，闭环相对同规模纯动作组的局部、两步、纯观测直接联合准确率分别增加 0.41、0.95、0.57 个百分点。直接决策的负对数似然下降，主要收益来自宏观项。冻结的原作战模型仍有更高的直接联合准确率。价值预测跨组别改善不稳定，播报也有错字。

[原始指标与样例](verified/phase2/metrics.json) · [首次试验](verified/phase2/first_pass.json) · [轨迹清单](episodes.json) · [设计](DESIGN.md) · [语料及出处](corpus/README.md) · [运行时](c_runtime/README.md)

## 一、为什么第一阶段没有形成闭环

- v1 的文字损失经过共享状态和字节读出，计算图没有经过动作算子的权重。固定编码器，改动动作算子不改变回答。反过来，回答也不能改变本步动作。无提问时没有主动播报监督。
- v1 训练用了 2,048 组合成样本，实机只取一局 768 个窗口。实机的命令字段为空。固定句式只需在两个备选中分辨，实机却要对抗完整候选、偏置、低温度和历史先验。一次位移也不会自动延续到下一次调用。
- 旧实机留出局中，预测均方误差从 0.18440 降到 0.13443，局部联合从 60.03% 变到 59.98%，两步从 60.73% 变到 60.35%。每组编码器有自己的潜坐标，预测距离并不约束宏观首选的分数差。微操原本已接近饱和。
- 旧读出独立裁决八个位和结束位。多字节的前导与延续位没有联合约束，结束位甚至可能截断一个汉字。历史实机问答中有 17/2,048 条非法序列。

## 二、消除平行分叉

新模型将原始中文三字节投影成连续信号，共用液态更新和专家投影。慢意图时间常数为 24 游戏秒。相同的动作算子处理物理后继、两步目标、文字意图和零意图。模型用硬选择的动作回写共享状态，训练中通过直通估计让解说损失回到动作算子。下一步继续使用融合状态。生成过程不需要句库，不把模型自己的播报当成队友新命令。

| 项目 | v1 | 第二阶段 |
|---|---:|---:|
| 新增状态、潜变量、动作表示 | 64、32、24 | 128、64、48 |
| 专家数与激活数 | 4 选 2 | 6 选 2 |
| 预测器隐藏层 | 96 | 192 |
| 动作算子隐藏层 | 96、64 | 192、128 |
| 可训练参数 | 98,172 | 490,924 |
| 冻结原作战模型 | 97,961 | 97,961 |
| 部署参数合计 | 196,133 | 588,885 |
| 训练用目标编码器参数 | 51,876 | 144,838 |
| 原生权重文件字节 | 784,552 | 2,357,224 |

审计覆盖模块、源码、运行算子及全部 32,768 种读出位模式。嵌入层为零，反馈和解说无英文语料。训练使用 72 条社区资料改写的攻略、184 句自拟反馈和 40 条整句解说标注。24 类攻略中有 23 类得到当前帧匹配，补给断线为零。对方阵营知识仅由苏军视角对齐。""")
    g=r["gradient_audit"]["norms"]
    put(f"""
在复核集首批 128 帧上，解说损失对动作输出矩阵的梯度范数为 {g['motor']:.6f}，对动作编码矩阵为 {g['action']:.6f}。关掉直通估计，动作输出矩阵梯度断开，前向状态保持一致。这证明训练路径连通，收益仍需看对照。

## 三、对照实验

六局训练共 27,491 个连续三帧窗口，代次为 1552 和 1560。第二阶段各组共用相同初始权重、批次索引、冻结先验、参数量、三路基础动作监督和优化步数，种子 42、73 各 1,400 步，每批 96。多模态另有控制干预、解说和包含额外行为监督的攻略辅助损失，计算预算更高。打乱组只把攻略在批内循环移位，偶有同类碰撞。语言读出先单独调 450 步，部署固定用种子 42，再在训练局上单独调读出 1,800 步。没有按复核成绩选种子。

首次试验在跨地图五局上出现了点位指令干扰微操、宏观细节解说失真。首次整句一致率为 45.24%，条件远近首步命中 99.41%，同微操可用且命中仅 4.69%。随后增加未请求动作分布约束、连续动作与控星信息的残差保留、物理意图增益限制，并重训全部组。首次试验按文件顺序取窗口，最终反馈探针固定随机抽样，前后数字不构成单变量消融。

以下三组都按整局隔离。**首要依据是另留的复核五局**，地图 1、3、4、5、6 中只有 5 未见。跨地图五局为地图 0、2、7，曾用于首轮诊断。旧留出局为地图 0 第 1554 代，早于部分新训练轨迹，只作历史参照。复核与跨地图轨迹均为第 1561 代。未把五局中的上万个重叠窗口当成独立对局。v1 两种子为历史权重在相同留出数据上重放，训练量不同。冻结原作战模型单列。

三项联合和负对数似然仅在标签齐全时统计，后者为三个条件分布负对数之和，单位为自然对数，不含门。局部与两步使用真实后继或未来目标，只用于离线逆推。直接决策不看未来。价值目标为历史宏观奖励的 0.99 折扣回报。\n""")
    folds=[("confirm","独立复核五局"),("test","跨地图诊断五局"),("v1test","历史留出一局")]
    arms=[("v1","v1 多模态"),("action","同规模纯动作"),("shuffled","打乱攻略"),("closed","中文闭环")]
    for fold,title in folds:
        a=r["means"][fold]
        base=r["frozen"][fold]
        put(f"### {title}，共 {a['closed']['n']:,} 个窗口，完整标签 {base['joint_n']:,} 个\n")
        rows=[]
        for k,name in arms:
            v=a[k]
            rows.append([name]+[num(v[z]) for z in ("mse","normalized_mse","value_mse","value_mae")]+[
                pc(v[n]["joint"])+" / "+num(v[n]["nll"]) for n in ("local","goal2","direct")])
        rows.append(["冻结原作战模型","—","—","—","—","—","—",pc(base["joint"])+" / "+num(base["nll"])])
        table(["组别","潜变量 MSE","归一化误差","价值 MSE","价值 MAE",
               "局部联合 / NLL","两步联合 / NLL","直接联合 / NLL"],rows)
    put("复核五局按种子拆分。数值为闭环减同规模纯动作。\n")
    rows=[]
    for seed in (42,73):
        a,b=(r["scores"]["confirm"][f"{k}_{seed}"] for k in ("action","closed"))
        rows.append([seed]+[pp(b[k]["joint"]-a[k]["joint"]) for k in ("local","goal2","direct")]+
                    [num(b["value_mse"]-a["value_mse"]),num(b["direct"]["nll"]-a["direct"]["nll"])])
    table(["种子","局部百分点","两步百分点","直接百分点","价值 MSE 变化","直接 NLL 变化"],rows)
    put("""复核集直接宏观从 65.28% 到 65.91%，微操从 98.28% 到 98.27%，点位从 97.49% 到 97.45%。直接联合有四局上升，一局下降约 0.16 个百分点。两步联合五局均上升。打乱攻略的潜变量误差还能更低，正确配对的两步准确率却更高。该差异支持继续研究局势对齐，不能归因于某一条攻略，也没有证明微操自主能力提升。

价值回归在复核集两种子方向相反，且在跨地图五局与旧留出局上都落后于同规模纯动作组。折扣回报取决于后续整局走势，训练只有六局，同一宏观标签还会在多个小队出现。现有对照无法区分分布偏移、回报方差与辅助梯度竞争各自的影响。冻结原作战模型直接联合仍领先，暂不建议换权重上线。

## 四、首帧中文干预与多步响应

实机轨迹没有玩家口述标签。60 句口语整句未参加训练，与训练语料无重合，五组成对目标分别检查两项均合法的同小队连续窗口。每组最多抽 256 个起点，每个起点双向各试一次，轮换六对表达。第一个时刻输入原句，后续仅用自身状态和动作历史，战场与候选仍取记录。概率变化对照同一窗口无指令分支。四步约跨 4.5 游戏秒。以下为固定部署种子 42 在复核五局上的结果。\n""")
    p=r["prompts"]["confirm_closed_42"]
    old=r["prompts"]["confirm_v1_42"]
    names=dict(macro="工兵或步兵",micro="争油或扩地",point="最近或最远",contact="争星或接敌",retreat="争星或回撤")
    rows=[]
    for key,v in p.items():
        first,last=v["steps"][0],v["steps"][-1]
        rows.append([names[key],v["eligible"],v["trials"],pc(old[key]["steps"][0]["top1"]),
            *[pc(j["top1"]) for j in v["steps"]],pc(v["all_steps"]),pp(first["lift"]),pp(last["lift"])])
    table(["要求","可取窗口","试次","v1 首步","首步","第二步","第三步","第四步","四步全中","首步概率百分点","第四步概率百分点"],rows)
    put("""v1 历史中文微操 14.06% 来自另一套合成指令。上表的 v1 在相同新口语、同窗口上重放，首次输入后不再提供文字。点位栏只衡量历史候选上的条件排序。把动作改选导致的点位不可用也算失败后，首步为 68.75%，四步全中为 60.55%。油区微操首选也不保证实地点位是油点。\n""")
    rows=[]
    for key,v in r["long"].items():
        if v["eligible"]:
            rows.append([names[key],v["windows"],pc(v["steps"][0]["top1"]),pc(v["steps"][-1]["top1"]),
                         pp(v["steps"][-1]["lift"]),pc(v["all_steps_usable"])])
    table(["十二步窗口","起点","首步","第十二步","末步概率百分点","全程可用且命中"],rows)
    put("十二步约跨 16.5 游戏秒。宏观末步接近二选一，持续强度会下降。回撤只有七个长窗口。以下列出成功和失败样例，序列按时间排列，动作仅列被要求的轴。负一表示无法复用该点位。\n")
    rows=[]
    for key,j,axis in (("macro",0,0),("macro",-1,0),("micro",-1,1),("micro",0,1),("point",2,2),("point",0,2)):
        a=p[key]["examples"][j]
        rows.append([a["text"],f"{a['episode']} / {a['squad']} / {a['t'][0]:.1f}",seq(a["target"]),
                     seq(x[axis] for x in a["choice"]),prob(a["without"]),prob(a["p"])])
    table(["首帧原话","局号 / 小队 / 起秒","目标","首选","静默概率","干预概率"],rows)
    put("""点位概率即使接近一，微操改变时也会出现负一。上述逐帧概率是模型分布，不能用来估算命令成功率。

## 五、无文字主动解说

逐帧从模型实际首选回写后的状态贪心生成。用训练前定义的语义条件和整句参考对照，要求原始字节全等。复核帧未见，句子来自有限标注，分数不等同于开放式语言能力。参考覆盖所表达的决定，部分句子只谈微操或控星。没有把没有提及的宏观项当成语言正确的单独证据。\n""")
    rows=[]
    for fold,name in folds:
        c=r["comments"][fold]
        u=r["scores_broadcast"][fold]
        rows.append([name,c["n"],pc(c["utf8"]),pc(c["nonempty"]),pc(c["exact"]),
            pc(c["action_flip_changed"]),pc(c["action_flip_exact"]),pc(u["coverage"]),pc(u["accepted_exact"])])
    table(["数据","帧","合法 UTF-8","非空","原始一致","换动作后改口","换后整句正确","可选播报覆盖","播报一致"],rows)
    u=r["scores_broadcast"]["confirm"]
    put(f"""固定观测，将争星换成扩地、其他微操换成争星，清空旧点位再回写。复核集读出校准前，替换后的一致率为 {pc(r['comments']['confirm_before']['action_flip_exact'])}。原始输出全部合法，其中 {u['strings_only_han_and_period']:,} 条只含常用汉字区字符和句号。置信门要求完整结束、字符范围合规且每个有效位和结束判断的绝对分数至少为 2。该门在首轮检查后增设，是事后分析。通过 {u['spoken']:,} 条，仍有 {u['spoken']-u['accepted_correct']} 条未通过整句核对。门只决定是否展示，不能改写任何字节。

样例来自按局号、微操、宏观去重的可播记录。局号为清单从零起算的位置。控星差是占有胜利点数之差，比分为剩余票数。动作括号内是零起算的编号，距离使用轨迹量纲。\n""")
    macro=["一营","二营","三本","四本","工兵","动员兵","惩戒营","侦察车","狙击手","机枪班","迫击炮班","齐斯班","轻坦","自行火炮","中坦","驱逐坦克"]
    micro=["争星","争油","扩地","断线"]
    examples=u["examples"]
    rows=[]
    for ep in range(12,17):
        group=[s for s in examples if s["episode"]==ep]
        selected=next((s for s in group if s["choice"][1]==(ep-12)%3 and (s["choice"][1]!=1 or s["point"]["kind"]=="油点")),group[0])
        for a in [selected]+([group[1]] if ep==12 else []):
            ma,mi,pt=a["choice"]
            detail=a["point"]
            prod=macro[ma] if 0<=ma<len(macro) else "空"
            rows.append([f"{ep} / {a['squad']} / {a['seconds']}",f"{a['mp']} / {a['fuel']}",
                      f"{a['vp'][0]} 比 {a['vp'][1]} / {a['stars_delta']:+}",pc(a["hp"]),
                      f"{prod}({ma})",f"{micro[mi]}({mi})",f"{detail['kind']}({pt}) / {detail['distance']}",a["line"]])
    table(["局 / 小队 / 秒","人力 / 油","比分 / 控星差","生命","宏观意图","微操","点位槽 / 距离","原始中文"],rows)
    bad=r["comments"]["confirm"]["errors"][0]
    put(f"""反例为第 {bad['episode']} 局小队 {bad['squad']} 在 {bad['seconds']} 秒，输出“{bad['generated']}”，参考为“{bad['expected']}”。合法编码仍可能乱码。另取 512 个连续十二步起点，不给文字，第十二步整句一致率为 {pc(r['sequence_no_text']['confirm'][-1]['exact'])}。

## 六、潜状态健康度与原生开销
""")
    table(["复核五局","状态有效秩","潜变量有效秩","供给","需求","传递","缺口"],
          [[name,f"{v['h']['effective_rank']:.2f}",f"{v['z']['effective_rank']:.2f}"]+
           [num(v["sadl"][m]) for m in ("supply","demand","k_tr","deficit")]
           for k,name in arms for v in [r["means"]["confirm"][k]]])
    put("供给仍低于需求，瓶颈为状态激励。旧留出局中新闭环的供需为 0.5464 和 0.7629，v1 为 0.3694 和 0.6066。绝对秩上升也受扩容影响。\n")
    native=r["native"]
    table(["单小队调用","中位数毫秒","第九十五百分位毫秒","平均输出字节"],
          [[name,f"{v['median_ms']:.4f}",f"{v['p95_ms']:.4f}",f"{v['output_bytes_mean']:.2f}"]
           for k,name in (("direct","纯观测动作"),("feedback","中文反馈与动作"),("comment","纯观测动作与解说"))
           for v in [native["latency"][k]]])
    put(f"""本机第十四代英特尔酷睿 i7-14700KF，单线程 CPU，三项各预热 40 次、测 1,000 次。反馈为“{native['latency']['message']}”。包含调用、原作战模型更新、合法首选、可用点位与动作回写，不含观测采集、调度和游戏派发。全程未用显卡训练或推理。各路径共用只读对象 2,357,224 字节，每队持久状态 968 字节。输入 2,540 字节，结果结构 4,060 字节，播报缓冲最多 60 字节。编译器报告 C 探针栈帧 12,960 字节，已含结果结构，不等于进程峰值。

C11 和 C++17 各测 320 次，含四帧连续状态与显式目标。首选、贪心字节、播报门全部一致。最大绝对误差为 {max(native['c11']['max_abs'].values()):.8f}。旧版两种参数布局及损坏文件测试见[测试记录](verified/phase2/pytest.log)。

## 七、隔离与接入建议

两份冻结权重前后哈希与修改时间相同。运行中的桥接文件在工作期间发生变化，记录开始哈希为 `{recorded['before']['coh2_fastsim_bridge.dll']['sha256'][:16]}`，第二次记录变化后为 `{recorded['later']['coh2_fastsim_bridge.dll']['sha256'][:16]}`。本机先后记录到 01:54:19 和 02:01:33 的修改时间，见[分段快照](verified/phase2/isolation.json)。本任务未写入、重编译或调用该文件，无法从哈希判定修改者。全部编译输出位于本子目录。当前轨迹头已区分新旧奖励语义，本报告只适用于归档的 GYM2。

1. 在隔离副本先做影子回放。按局和小队保存记忆，先验证宏观聚合与储蓄门，按新微操重新生成点位。旧点位不可跨动作复用。
2. 分开记录玩家反馈、模型意图、聚合后的最终选择、回执和生效证据。实际选择不同时重做动作回写。按事件去重播报，保留低置信静默。
3. 单独建立 GYM3 的奖励与价值基线。扩大未见地图和对局，优先验证宏观掉效、点位可用性和罕见撤退。达到冻结策略水平后再考虑隔离实机试验，核实槽位、己方内置 AI 关闭、对方难度及自然结局。
""")
    return "\n".join(lines)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("-o",type=Path,default=ROOT/"RESULTS.md")
    dst=p.parse_args().o.resolve()
    if not dst.is_relative_to(ROOT) or dst.suffix not in (".md",".txt"):
        raise ValueError("use a local .md or .txt report")
    stats=json.loads((PUB/"metrics.json").read_text(encoding="utf8"))
    assert sha(PUB/"inference.pt")==stats["calibration"]["weights"]
    assert sha(PUB/"unified.mja")==stats["native"]["sha256"]
    dst.write_text(report(stats),encoding="utf8")
    print(dst)

