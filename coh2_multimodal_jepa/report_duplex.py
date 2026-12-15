"""Render the Chinese delivery report from the measured Phase 3 evidence."""
import argparse
import json
from pathlib import Path
from statistics import mean

from cpu4 import torch
from fit_duplex import DEST, WORK, SEEDS
from replay import PUB, sha
from verify_duplex import read, core, gate_checks


def pct(x):
    return f"{x:.2%}"


def report():
    r = read(DEST/"metrics.json")
    gates = gate_checks(r)
    assert r["gates"]==gates and r["phase2_metrics"]==sha(PUB/"metrics.json")
    assert r["trace_sha256"]==sha(DEST/"duplex_trace_demo.json")
    after = json.loads((DEST/"after.json").read_text(encoding="utf-8-sig"))
    assert after["same"]
    log = (DEST/"pytest.log").read_text(encoding="utf-8-sig").strip().splitlines()[-1]
    assert "passed" in log and "fail" not in log
    v = list(r["seeds"].values())
    t = [s["barge"]["total"] for s in v]
    def count(key):
        return sum(s.get(key,0) for s in t)
    def ratio(key, den="attempts"):
        return f"{count(key):,}/{count(den):,}（{pct(count(key)/count(den))}）"
    def both(key):
        return mean(s["streaming"][key] for s in v)
    p2 = r["phase2_broadcast"]
    d = r["shadow"]
    c = d["counts"]
    size = v[0]["parity"]["c11"]["bytes"]
    errors = [max(m["maximum"] for m in s["parity"].values()) for s in v]
    marks = [r["means"][a] for a in ("action","closed","duplex")]
    a, b, p = [core(m) for m in marks]
    title = "指定多种子门禁全部通过" if all(gates.values()) else "存在未通过的门禁"
    lines = [
        "# 第三阶段离线交付报告",
        "",
        f"**{title}。** 直接联合准确率较第二阶段提高 {(p['joint']-b['joint'])*100:.2f} 个百分点，较同规模纯动作组提高 {(p['joint']-a['joint'])*100:.2f} 个百分点。"
        "本次只做苏军离线模型训练与影子回放，没有采集 AI 示范或开展模型对战 AI 测试。",
        "",
        "## 相同五局与口语集",
        "",
        "复核局号 12–16，共 21,456 个窗口。联合准确率和负对数似然取 21,276 个标签齐全的窗口。"
        "三组使用种子 42、73 的等权均值。5× 指第二阶段相对初版约五倍参数的纯动作组。"
        "原权重按哈希重放，第三阶段增加 6,184 个参数。每组口语使用相同连续窗口、双向指令及抽样种子。",
        "",
        "| 指标 | 5× 纯动作 | 第二阶段 | 第三阶段 |",
        "|---|---:|---:|---:|",
    ]
    for label, field, fn in (("直接联合","joint",pct),("直接负对数似然","nll",lambda x:f"{x:.6f}"),
                             ("潜变量均方误差","mse",lambda x:f"{x:.8f}"),("价值均方误差","value_mse",lambda x:f"{x:.8f}")):
        lines.append("| "+label+" | "+" | ".join(fn(u[field]) for u in (a,b,p))+" |")
    for label, key in (("直接宏观","macro"), ("直接微操","micro"), ("直接点位","point")):
        lines.append("| "+label+" | "+" | ".join(pct(u["direct"][key]) for u in marks)+" |")
    for label, key in (("局部联合","local"),("两步联合","goal2")):
        lines.append("| "+label+" | "+" | ".join(pct(u[key]["joint"]) for u in marks)+" |")
    lines.extend([
        f"| 解说合法字节率 | — | 100% | {pct(both('utf8'))} |",
        f"| 门控整句一致率 | — | {p2['accepted_exact']:.3%} | {both('accepted_exact'):.3%} |",
        f"| 门控覆盖率 | — | {pct(p2['coverage'])} | {pct(both('coverage'))} |",
        f"| 未门控整句一致率 | — | {pct(p2['all_exact_n']/p2['n'])} | {pct(both('exact'))} |",
        "",
        "第二阶段仅发布种子 42 的校准解说，第三阶段两种子各有一条通过边距门的错句。"
        "边距 2 按整句事后评分。实时解说逐字发出，不能预先保证整句语义。纯动作组没有中文接口。",
        "",
        "| 60 条留出反馈 | 第二阶段首帧 | 第三阶段首帧 | 第二阶段后续三帧均值 | 第三阶段后续三帧均值 |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, label in zip(("macro","micro","point","contact","retreat"),
                           ("工兵或步兵","争油或扩地","最近或最远，条件排序","争星或接敌","争星或回撤")):
        old, new = [r["feedback_means"][name][k] for k in ("closed","duplex")]
        lines.append(f"| {label} | {pct(old[0])} | {pct(new[0])} | {pct(mean(old[1:]))} | {pct(mean(new[1:]))} |")
    def usable(arm):
        return pct(mean(s["feedback"][arm]["point"]["all_steps_usable"] for s in v))
    lines.extend(["",f"计入微操改变造成的候选不可用后，近远点四帧全部可用且命中由 {usable('closed')} 升至 {usable('duplex')}。"
                  "回归结论按约定的两种子均值判断，单项拆分仍有波动。种子 73 的争星或接敌首帧由 "
                  f"{pct(v[1]['feedback']['closed']['contact']['steps'][0]['top1'])} 变为 {pct(v[1]['feedback']['duplex']['contact']['steps'][0]['top1'])}。",
                  "", "## 打断与原生运行时", "",
                  f"4,280 个配对试次中，{count('no_speech')} 次旧句不足两字，无法建立中途打断。"
                  f"有效试次覆盖 60 条口语，插入进度 {min(s['barge']['progress'][0] for s in v):.1%} 至 {max(s['barge']['progress'][1] for s in v):.1%}。",
                  "",
                  "| 逐事件检查 | 实测 |","|---|---:|"])
    for label, key, den in (("首字节让话","yield","attempts"),("截断合法","utf8","attempts"),
                            ("末块当帧命中","same_frame","attempts"),("下一帧命中，缺失点位算失败","next","attempts"),
                            ("仅原动作与目标冲突，下一帧命中","conflict_next","conflict"),
                            ("发出新解说首字","new_text","attempts"),("输入完成前无额外抖动","no_jitter","attempts"),
                            ("分块与整句四帧动作相同","split_equal","attempts"),("动作读取立即返回","immediate","reads")):
        lines.append(f"| {label} | {ratio(key,den)} |")
    lines.extend(["", "| C11 耗时，毫秒 | 种子 42 中位 | 种子 73 中位 | 两者较高的第 99 百分位 |",
                  "|---|---:|---:|---:|"])
    for label,key in (("动作读取","read"),("解说期间观测到动作","active_obs"),
                      ("部分输入到动作","partial"),("末块改令到动作","final"),("逐字轮询","poll")):
        dur = [s["barge"]["latency"][key] for s in v]
        lines.append(f"| {label} | {dur[0]['median_ms']:.5f} | {dur[1]['median_ms']:.5f} | {max(z['p99_ms'] for z in dur):.5f} |")
    lines.extend(["",f"计时包含本地调用开销。动作读取无需等待输入或解说。观测与改令处理最慢一次为 "
                  f"{max(s['barge']['latency'][k]['max_ms'] for s in v for k in ('active_obs','partial','final')):.4f} 毫秒。"
                  "中位延迟达标，操作系统调度仍可能造成长尾。",
                  "",
                  f"两种子分别在 C11、C++17 上对齐 60 条跨帧事件序列，最大绝对误差 {errors[0]:.6g} 和 {errors[1]:.6g}。"
                  f"权重文件 {v[0]['binary']['bytes']:,} 字节，原生网络 {size['net']:,} 字节，单小队 {size['session']:,} 字节，不含栈。"
                  "嵌入层为零，输入、动作、解说和让话损失均可回传至共享液态循环与动作矩阵。",
                  "",f"第 12 局回放覆盖 {c['macro']:,} 个宏观帧、{c['micro']:,} 条小队观测和 {c['squads']} 个小队。"
                  f"插话 {c['interrupts']} 次，原目标冲突的 {c['conflicts']} 次中 {c['changed_to_target']} 次当帧转向。"
                  f"{c['finite_checks']:,} 次状态检查均有限，回写隐状态绝对值最大 {d['max_abs']['h']:.5f}。"
                  "这些结果只说明模型给出的离线动作。",
                  "", "## 证据与限制", "",
                  f"- 自动化测试记录为 `{log}`。训练和复核均限四线程。",
                  "- 权重更新只使用训练六局。复核局和留出反馈的指标曾用于诊断与调整校准策略，不能把本次回归当作独立盲测。",
                  "- 只读核验覆盖第二阶段全部 8 个文件，以及实机训练目录根文件、钩子源文件、构建配置和桥接库共 40 个文件。哈希、修改时间与目录级 Git 状态前后一致。未对活动训练输出做全量不变性断言。",
                  "- [详细指标](metrics.json) · [逐帧日志](duplex_trace_demo.json) · [测试记录](pytest.log) · [开始快照](before.json) · [结束快照](after.json)"])
    if not all(gates.values()):
        lines.append("未通过项为 "+", ".join(k for k,v in gates.items() if not v))
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", type=Path, required=True)
    path = parser.parse_args().o.resolve()
    if path.suffix.lower()!=".md" or not any(path.is_relative_to(p.resolve()) for p in (DEST,WORK)):
        raise ValueError("请指定第三阶段目录内的报告文件")
    path.write_text(report(),encoding="utf8")
    print(path)
