"""Generate the requested audit with directly linked admission logs and measured scores."""
from diagnose3 import HIST,OUT,load,RUNS,describe,mean,Counter,sha
from policy import ROOT,ACTIONS,HOSTS,BUILD,DLL,PPO
from statistics import median
import re
import argparse
BASE='../hook/build/unified_1v1_v2/'
R=BASE+'runs/'
D=BASE+'hotfix3/'
doc=[]
def p(t):
    doc.append(t.strip()+'\n')
def table(h,rows):
    doc.append('| '+' | '.join(h)+' |\n|'+'---|'*len(h)+'\n'+
        ''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows))
def link(title,target):
    return '['+title+']('+target.replace(chr(92),'/')+')'
def tech(x,k,field='t'):
    return next((t.get(field,'—') for t in x['ownTech'] if t['tier']==str(k)),'—')
def pair(xs,f):
    return ' → '.join(str(f(x)) for x in xs)
def fmt(xs):
    return '/'.join(map(str,xs))
def historic():
    h=load(OUT/'history.json')
    m=load(OUT/'matched.json')
    a,b=[h[k] for k in HIST]
    rows=[[d['rows'][f'eg0{i}_base'] for i in range(8)] for d in (a,b)]
    pairs=list(zip(*rows))
    p('## 1　同父代逐图取证')
    p('两次运行依次为 '+'、'.join(link(k,R+k+'/evaluation/report.json') for k in HIST)+
      '。评估目录由 report.json 汇总，每局按 verified.json 的 attempts 长度定位最终目录。逐局复算 native.log 的 P5_CAPTURE 与 TTC2 计数，核对 result.json 的 passed 和权重指纹。训练另读每轮 complete.json 和对应日志。两组 32 个位置的阵容摘要一致。初代均由 V1 的 20261218_025002_56472 扩展，苏军来自第 48 轮、东德第 46 轮。共享主干和旧行沿用原权重，新增特征、先验与候选生成有变化。')
    p('表中箭头统一为 Hotfix 1 → Hotfix 2。图名下的 1、2 可直接跳至原始日志。Arnhem 的第二次运行使用 /1，/0 因退出未通过而排除。/0 的 105 油和 40 次路线排除不能并入 /1。')
    table(['图与日志','净 VP','时长 s','占点','燃料点','VP 点','T3 完工 s','T4 完工 s','首中坦 s','中坦数','损失 L','总部终血'],[
        [x[0]['map']+' '+' '.join(link(str(j+1),R+v['file']) for j,v in enumerate(x))]+[pair(x,f) for f in [
        lambda v:int(v['result']['delta']),lambda v:round(v['result']['seconds']),lambda v:v['result']['capture'],
        lambda v:v['capByKind'].get('1',0),lambda v:v['capByKind'].get('3',0),lambda v:tech(v,3),lambda v:tech(v,4),
        lambda v:v['first'][0]['seen'] if float(v['first'][0]['seen']) else '—',lambda v:v['result']['medium'],
        lambda v:v['pressure'][0]['L'],lambda v:v['pressure'][0]['lastHP']]] for x in pairs])
    p('东德从 5/8、+25.375、T3/T4 8/7、19 辆中坦、377 次占点，降到 1/8、−167.25、8/4、10 辆、272 次。合计战斗时长 17,232 → 14,145 秒，每千秒占点 21.88 → 19.23。按旧速率分解，105 次差额约 67.5 次来自对局缩短，37.5 次来自单位时间效率下降。这是算术分解，输得早本身也是结果。')
    p('### 经济与建设时间线')
    p('前四列时间窗为宏观帧 200/400/600/800，即约 301/601/901/1201 秒的累计占点。经济截面取第 400 帧，顺序为人力、燃料、燃料收入、人口、己方点、己方 VP 点。峰油按 GYM_FIRST_MT 的统计窗口。工兵时长按选中至终态回读累加，包含行路和中断，不能等同于净损失工时。')
    table(['地图','累计占点','601 秒经济','峰油','T3 最后下单至完成 s','沙包工兵 s','炮工兵 s','产兵指令','占点指令'],[
      [x[0]['map']]+[pair(x,f) for f in [lambda v:fmt(v['capByTime']),lambda v:fmt(map(int,v['steps']['400'][1:7])),
      lambda v:v['first'][0]['peakFuel'],lambda v:tech(v,3,'elapsed'),lambda v:round(v['engWindow'].get('sandbag',0),1),
      lambda v:round(v['engWindow'].get('lefh',0),1),lambda v:v['orders'].get('PROD',0),lambda v:v['orders'].get('CAP',0)]] for x in pairs])
    p('第 400 帧平均油速 26.625 → 19.625，库存 66.25 → 47.125，人口 42.875 → 44.25。T3 完工均值 602.15 → 677.34 秒，最后下单到完工仅 36.19 → 36.94 秒。延迟主要在下单前。Arnhem、Angoville 和 Bayeux 的首中坦窗口峰油仅 80、76、92，均低于普通四号的 120 油，三局都没买炮。')
    p('### 动作冲突与苏军专家 AI 可见证据')
    p('编组是 UNIT_SEEN 的工兵、掷弹兵、Pak40、普通四号事件数，可能含重操。压境为总部或任一建筑 60 范围内可见敌车帧数及其中未分配反坦克炮守卫的帧数。对手人口是 LOCK3472 采样峰值。自修取苏军专属 vehicle_crew_repair_toggle_mp 的 EXECUTED 事件，不能推出独立车辆数或修满数。')
    table(['地图','己方编组','敌车压境/无守卫','对手峰人口','苏军自修事件','CAP 遇敌改攻/工兵改攻','危险排除','沙包/绿盾/规避生效','炮选择/建成/弹幕生效'],[
      [x[0]['map']]+[pair(x,f) for f in [lambda v:fmt(v['ownUnits'].get(k+'_squad_mp',0) for k in ('pioneer','grenadier','pak40_75mm_at_gun','panzer_iv')),
        lambda v:fmt(v['pressure'][0][k] for k in ('veh60','noGuard')),lambda v:int(v['cpuPeakPop']),
        lambda v:v['executed'].get('vehicle_crew_repair_toggle_mp',0),lambda v:fmt([v['contactCap'],v['engAtk']]),lambda v:sum(v['avoid'].values()),
        lambda v:fmt(v['actions'].get(k,{}).get('effective',0) for k in ('sandbag','green','evade')),
        lambda v:fmt([v['actions'].get('lefh',{}).get('chosen',0),v['actions'].get('lefh',{}).get('effective',0),v['actions'].get('barrage',{}).get('effective',0)])]] for x in pairs])
    p('两次均为专家难度 3，bridgeB 双方轨道 5575 与 6117。损失 L 合计 54 → 76，总部归零 1 → 5，敌车压境帧 569 → 1,638，无守卫 248 → 1,119。自修事件 34 → 46，扩大到训练后每局 6.37 → 5.41。日志不含敌方完整生产队列，无法从己方 UNIT_SEEN 或人口峰值还原近卫、120 迫击炮、T-34/85 的真实出兵率。没有证据表明 AI 被单独加成。')
    p('### 路径级结论与训练交叉核对')
    p('1. 沙包的候选条件允许覆盖宏观 CAP，32 次选择中 30 次与 CAP 同帧，执行期间占用工兵。沙包工兵窗口约 51 → 582 秒，T3 前选择 1 → 19。遇敌改攻由 0 升到 113，99 次确认生效，101 次覆盖 CAP，57 次来自工兵，29 次距离大于 24。forget 还会清掉占点参与记录。它们有直接的指令冲突证据。')
    p('2. 明示 V2_AVOID 排除合计 18 次，前 600 秒仅 2 次。另有 C++ 的 exposedPoint 预筛及 pf[9] 特征覆盖和重复扣分，不会全部写入这条日志。原先单个普通敌兵也可引起干扰。单靠 12 秒排除无法解释整组落差。')
    p('3. 基线 105 炮 7 个机会、3 次购买、2 门建成，购买均晚于 T4 和首中坦，Caen 只剩约 50.28 油时仍付款。第 6 轮候选 11/11、建成 8 门，其中 3 次在 T4 前付款，2 次在首中坦前或全局无中坦。每次占用 400 人力、50 油、13 人口，旧 SAVE 还能提前压制生产。它会放大训练和后续补车风险，解释不了三场零中坦基线。')
    p('复核维修路径时，'+link('早期代码快照','../hook/build/unified_1v1_v2/hotfix2/nosave/service.scar')+' 与 '+link('本次修改前的实现',D+'before/service.scar')+' 显示搜寻距离从 181 改为通常 83、重伤 150，并排除了建议占点和正在赶路的工兵。找不到工程兵时不再建立预约。该早期快照用于定位实现差异，不能单凭目录名认定为历史二进制的精确源码。历史两次基线的野外维修条件头分别实效 12 次和 3 次，所有满血放行 45 次和 14 次。')
    p('4. 逐轮有效样本中，东德对苏军 167/343、−0.56 → 44/189、−141.95，八张图平均净 VP 全降。每局约 600 秒时累计占点 18.69 → 18.65，中坦 2.32 → 1.60，总部归零 62/343 → 61/189。T3 前沙包 68 → 303，前 600 秒占点转攻击 243 → 585。第二组 309 次存炮，36 局早于首中坦，193 次选择、139 门建成，24 局早于首中坦或未出中坦，40 局早于 T4 或未上 T4。可确认的干扰链为抢指令、资源和补员窗口收窄、装甲与防线断档，随后丢点及提早结束。各环节对胜率的独立贡献尚无法量化。')
    table(['训练地图','胜局/局数','平均净 VP','每局中坦','总部归零','每局前 600 秒占点'],[
       [k]+[pair([m[n]['byMap'][k] for n in HIST],f) for f in [lambda x:fmt([x['wins'],x['n']]),
           lambda x:round(x['dvp']/x['n'],1),lambda x:round(x['mt']/x['n'],2),lambda x:x['hq_lost'],
           lambda x:round(x['cap600']/x['n'],2)]] for k in m[HIST[0]]['byMap']])
    p('复核材料包括 '+link('32×2 局细目及日志哈希',D+'history.json')+'、'+link('532 局训练对照',D+'matched.json')+' 和 '+link('原 Hotfix 2 同版重跑',D+'hf2_control/report.json')+'。原版复跑前两图苏军 +396、−413，东德 −221、−242。同摘要、同权重、同脚本的 explore=0 仍可出现不同战果，游戏世界随机种子没有锁定。不能用两份观察记录断言唯一因果。')
    collapse(a,b,m)

def collapse(a,b,m):
    p('## 2　苏军选择概率与规避质量')
    p('基线 5/8、+35.5、T4 8、中坦 21，第 23 轮 4/8、−29.75、T4 6、中坦 15。429 指发出规避指令的次数，其中 238 次回读生效、191 次中断。按每次二选一 PICK 的 logp 还原选择概率，选择时取 exp(logp)，拒绝时取 1−exp(logp)。')
    groups=[[b['rows'][f'es0{i}_{role}'] for i in range(8)] for role in ('base','candidate')]
    def cond(g,k):
        prob=[v['probability'][k] for v in g if k in v['probability']]
        counts=sum((Counter(x['actions'][k]) for x in g),Counter())
        return [fmt(counts[s] for s in ('opportunities','chosen','dispatched','effective','interrupted')),
                '%.3f–%.3f'%(min(v[0] for v in prob),max(v[2] for v in prob))]
    table(['动作','基线机会/选择/下发/生效/中断','概率范围','第 23 轮同口径','概率范围'],
          [[k]+cond(groups[0],k)+cond(groups[1],k) for k in ('evade','contact','finish','repair')])
    counters=[sum((Counter(v['evade']) for v in g),Counter()) for g in groups]
    table(['阶段','机枪弧','近战武器','其中距离>15','装甲','工事','压制','占点标志','未被击中','同敌<30秒','同班<15秒'],
          [[tag]+[c[k] for k in ('arc','smg','smgAbove15','armor','fort','suppressed','atCap','noHit','same30','any15')] for tag,c in zip(('基线','第 23 轮'),counters)])
    p('前五类是互斥原因，距离、占点、重复与命中标志可重叠。旧逻辑将远处推算射界、移动入弧和 20 距离内的近战威胁大量送入高优先级判断。原冷却主要记最后一次选中的目标，换目标再回头可绕过，拒绝后也能迅速重问。')
    table(['苏军训练轮','evade','contact','finish','repair'],[[i]+[round(b['training'][i-1]['t'][k]['after'],3) for k in ('evade','contact','finish','repair')] for i in [1,5,10,15,20,23]])
    p('表中是本轮训练样本更新后的条件均值。后三项仍有合法机会，但第 23 轮所有评估样本的选择概率都低于 0.5。旧 PPO 使用整局胜负及净 VP 的共享优势，同局重复机会反复取得同一方向的梯度。每步 KL 约束不能限制跨轮累积漂移。高频机会和整局信用分配可放大偶然关联，现有记录无法证明仅规避一项导致少出六辆中坦。')
    p('## 3　耗时取证')
    p('按 complete.json 实测全部轮次均值 707.52 → 1,223.31 秒。为排除重试和并行数差异，另取完整四并发、无重试、每轮 20 局的 35 轮与 18 轮。每波按实际墙钟最慢的进程分解，再将五波相加。')
    t1,t2=[m[n]['clock'] for n in HIST]
    table(['关键路径，秒/轮','Hotfix 1','Hotfix 2','变化'],[
      [label,round(t1[k],2),round(t2[k],2),round(t2[k]-t1[k],2)] for k,label in
        [('boot','local battle offline 至首帧'),('sim','首帧至自然终局'),('other','进程其余时间'),('gaps','波间间隔及采集'),('ppo','采集后的更新等'),('roundSec','合计'),('simSec','慢进程合计游戏内秒数')]])
    p('首帧前和仿真两项合计解释约 96% 的净增量。慢进程游戏内时长仅多约 0.62%，全样本平均时长约 1,977 → 1,998 秒，首 150 游戏秒已由 3.39 变为 5.33 墙钟秒。Hotfix 2 的 15 个失败尝试中有 5 次启动超时、9 次维修扣款未确认及 1 次扣款歧义，未见 episode deadline。短跑 20261219_204537_92380 同版的每局准备约 18.82 秒、每游戏秒 41.55 毫秒，长跑约 40.08 秒及 63.1 毫秒。历史 native.log 已过滤 PROF2，无法追溯每个 SCAR 函数的历史 CPU 增量。')

    quiet=[]
    for name in HIST:
        q=load(OUT/('early_'+name+'.json'))
        quiet.append({(r['key'],r['m'],r['h'],r['o']):r['t'] for r in q if not r['c'] and not r['cap']})
    keys=quiet[0].keys() & quiet[1].keys()
    p('另取同轮次场次、地图、己方和对手，四并发且没有重试的窗口。首帧到第 100 帧双方都没有 mask=5、mask=8388609 的抽样和 V2_AVOID 的共有 %d 对。均值 %.3f → %.3f 秒，其中 %d 对变慢。即使没有这三类记录也能复现回退，仍无法排除未触发抽样的常驻判断、机器争用和引擎负载。'%(len(keys),*(mean(d[k] for k in keys) for d in quiet),sum(quiet[1][k]>quiet[0][k] for k in keys))+
       '核对明细见 '+'、'.join(link('窗口 '+str(i+1),D+'early_'+n+'.json') for i,n in enumerate(HIST))+'。')

def fix():
    p('## 4　实现及修订依据')
    p('全部实现位于独立 V2 目录。未修改 AI 难度、对手轨道、局内计分、胜负奖励或地图阵容。执行脚本生成合法机会、执行指令并回读结果，条件头是否选用仍由模型决定。')
    p('- **占点与工兵。** overlay.py 保留原有 pf[9] 所有权输入，按多敌、距离和己方支援筛选危险点，健康满编的四人班可接近中等风险。低油断供时保留第二名恢复连通的候选。未上 T3 且不足 650 秒时不提沙包，沙包让位于 CAP。contact.scar 对占点中的工兵和其他步兵分别收窄威胁距离，保护实际转换中的旗点，排除无反坦克能力追车。')
    p('- **规避。** scar.py 对冲锋枪、喷火、机枪弧、工事及装甲分开判定，检查路径和可见落点。每班 16 秒，同一班对同一敌人选中后 42 秒、拒绝后 27 秒，切换目标不会擦掉旧冷却。首版苏军基线 144 次机枪弧选择仅 28 次生效，距离大于 30 的 111 次仅 13 次生效。修订版要求弧内距离不超过 30 且压制量小于 0.45，远弧不得改用最近敌人的压制理由重新入选。')
    p('- **东德兵力与预算。** 第二版优先补第三个掷弹兵班并收内炮位，实测战绩下降。第三版恢复前沿炮位，仅在 300 秒后且油速至少 20 时优先补第三个掷弹兵班，低油时保留工兵恢复连通的原有优先级。已有反坦克力量时允许补一次损失的机枪。基地只来一辆敌车而失去火炮时，留出重操时间后允许补炮。T4 认可两种四号，已有中坦且不告急时更早考虑升级。')
    p('- **维修与追击。** 东德基线野外维修机会从旧两版 186 → 12，首版和第二版为 20、30。第二版 665 条 HQ_DIVERT 中 548 条是同车同血量 1.51 秒内重复，Caen 占 549 条。日志是在尝试寻找工兵前输出的，不能视作 665 次真实改道。原 findEngineer 排除一切 CAP 提案及赶路状态。第三版在安全、至少两队工兵、没有建设任务、车血量不高于 80% 时，额外允许附近未进入旗圈且尚未实际转换旗点的赶路工兵参与维修选择。原权重保留，新增受损及严重故障输入正向初始化。补刀排除正在攻击同一目标的重复指令，并保留真实换目标及倒车反击。')
    p('- **苏军首车。** 第二版 es03 在 829.375 秒、119.418 油购买近卫，T4 在 1,234.4 秒完工。1,520.875 秒又出现 85 型存款，普通中坦最终未在终局前出现。两者不能解释整段延迟，但与首车共用人力。第三版将支援兵的情境加权放到首辆中坦出现后，450 秒后首车前有至少 55 油时暂停支援兵竞争。85 型未凑足全价时放行已有首辆普通中坦生产指令，仍允许后续存款和足额购买。')
    p('- **指挥四号与 105 炮。** commerce.scar 删除独立的 64 秒存炮，要求 T4、存活普通或指挥四号、8 CP、400 人力、110 油、25 空位且可安全施工。首版东德基线 8 次指挥四号成交，炮零机会。修订版指挥四号最多一次成交，105 炮最多建成一门。若已有指挥四号预算、至少 360 人力且模型预选愿建炮，安全时可在现有预算内再等最多 16 秒凑足 400。技术指令优先，失去屏护、无合法工位或超时则退回原竞争。评估以实际付款和建成、开火事件分别核验。')
    p('- **防止概率饱和。** joint.scar 与 policy.py 在合法场景传入距离、目标、预算等特征。ppo.cpp 对有样本的二元条件头使用对称熵项 0.04，规避、维修、遇敌和补刀步长 0.00125。保留逐步 KL 上限 0.025，不给条件头加锚点惩罚，未采样行原样保留。')
    p('- **耗时。** 付款与关键证据继续每 0.125 秒轮询。无待定动作或待证事件时战斗扫描间隔从 0.25 放至 0.5 秒。缓存和早退减少重复地形判断。每波上限 10 个封闭实例，按可用内存均分，不在上一波仍存活时滚动启动。启动容限从 90 提到 135 秒，完整退出、回放阻断和终局检查不变。修订版保留 PROF2 计数。')
def samples(d):
    import re,json
    if (d/'timing.jsonl').exists():
        data=[json.loads(l) for l in (d/'timing.jsonl').read_text().splitlines()]
        data=[i for i in data if i['key'].startswith('t')]
    else:
        data=[]
        for log in d.glob('round_*/*/*/native.log'):
            for l in log.read_text('utf8').splitlines():
                if '[PROF2] tps=' in l:
                    data.append({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',l)})
    if not data:return ['—']*6
    def ms(k):return sum(i['tps']*i[k] for i in data)/sum(i['tps'] for i in data)
    return [len(data)]+[round(ms(k),3) for k in ['Scar','World','Main','OutMain']]+['%.1f%%'%(100*ms('Scar')/(ms('Main')+ms('OutMain')))]
def rounds(d):
    return [load(f) for f in sorted(d.glob('round_*/complete.json'))]
def action_total(scores,k):
    return [sum(group['actions'][k][i] for group in scores) for i in range(5)]
def league(versions):
    p('## 5　模型对战专家 AI 测试')
    p('AI 示范采集为 0。基线与训练后都按相同 8 图、双方各 8 局，explore=0。每次取固定第 2 轮末权重，不按结果挑图、挑轮或替换失败战局。单组达标按至少 5 胜且平均净 VP 为正判断。8 局仅检验本组，不能证明长期稳定。')
    srows=[]
    for title,d,v in versions:
        for part,name in (('base','基线'),('candidate','两轮后')):
            for h in HOSTS:
                s=v['scores'][part][h]
                srows.append([link(title+' '+name,R+d.name+'/'+part+'/report.json'),side(h),str(s['wins'])+'/8','%+.3f'%s['dvp'],
                      s['t3'],s['t4'],s['medium'],s['capture'],fmt(s['actions']['evade'][:2]+s['actions']['evade'][3:4]),
                      '通过' if s['wins']>=5 and s['dvp']>0 else '未过'])
    table(['版本','阵营','胜局','平均净 VP','T3','T4','中坦','占点','规避机会/选择/生效','本组'],srows)
    p('训练阶段 PROF2 为约每两秒一次的采样，按 tps 加权，包含重试进程。主循环已经包括 SCAR 和 World，最后一列分母为主循环及循环外时间之和。')
    table(['版本','样本数','SCAR ms','World ms','主循环 ms','循环外 ms','SCAR 占比'],[[tag]+samples(d) for tag,d,v in versions])
    _,d,v=versions[-1]
    p('### 最终版本逐图实绩')
    p('每格均为基线 → 两轮后。维修一栏是全部维修服务按满血和已清除严重损伤条件放行的次数，含常规维修。条件头单列在后表。')
    details=v['diagnostics']
    buf=[]
    for h in HOSTS:
        for j in range(8):
            x=[details[f'e{h[0]}0{j}_{role}'] for role in ('base','candidate')]
            buf.append([side(h),x[0]['map']+' '+' '.join(link(tag,R+g['file']) for tag,g in zip(('基','训'),x))]+
               [pair(x,f) for f in (lambda a:int(a['result']['delta']),lambda a:a['result']['capture'],lambda a:tech(a,4),
                lambda a:a['result']['medium'],lambda a:len(a['service']),lambda a:a['actions']['evade']['effective'])])
    table(['阵营','地图','净 VP','占点','T4 秒','中坦','维修放行','规避生效'],buf)
    p('### 东德基线的时长和守备复核')
    hist=load(OUT/'history.json')
    inputs=[('Hotfix '+str(i+1),hist[n]['rows']) for i,n in enumerate(HIST)]+[(label,v['diagnostics']) for label,_,v in versions]
    probes=[]
    for title,records in inputs:
        group=[records['eg0%d_base'%i] for i in range(8)]
        n=sum(x['result']['seconds'] for x in group)
        cap=[x['result']['capture'] for x in group]
        probes.append([title,round(n),sum(cap),median(cap),round(sum(cap)*1000/n,2),
             sum(x['capByTime'][1] for x in group),sum(x['result']['medium']==0 for x in group),
             sum(int(x['pressure'][0]['lastHP'])==0 for x in group),
             sum(int(x['pressure'][0]['noGuard']) for x in group),
             sum(len(x['service']) for x in group)])
    table(['版本','合计 s','占点','中位数','每千秒','前 601 秒','无中坦局','总部归零','无守卫帧','维修放行'],probes)
    p('### 尚未恢复的胜利点控制')
    p('按 GYM_STEP 每 100 个宏观帧取一个样本，每个窗口显示持有至少两个 VP 的样本数、完全没有 VP 的样本数、总样本数。末段只统计尚未结束的对局，存在长局权重偏高的影响。危险等级按 V2_VP 变化日志分段积分，不代表该段内一定有班组被拒绝。')
    control=[]
    tests=[inputs[0],inputs[1],('第三版基线',v['diagnostics']),('第三版两轮后',v['diagnostics'])]
    for title,records in tests:
        role='candidate' if title.endswith('两轮后') else 'base'
        group=[records[f'eg0{i}_{role}'] for i in range(8)]
        row=[title]
        for lo,hi in [(1,400),(401,800),(801,99999)]:
            z=[r[6] for g in group for step,r in g['steps'].items() if lo<=int(step)<=hi and int(step)%100==0]
            row.append(fmt([sum(t>=2 for t in z),z.count(0),len(z)]))
        spans=Counter()
        for g in group:
            s=(RUNS/g['file']).read_text('utf8')
            last,risk=0,{}
            for t,i,l in re.findall(r'V2_VP t=(\S+) point=(\d+) level=(\d+)',s):
                t=float(t)
                spans[sum(q>=2 for q in risk.values())]+=t-last
                last=t
                risk[i]=int(l)
            spans[sum(q>=2 for q in risk.values())]+=g['result']['seconds']-last
        control.append(row+([round(sum(spans[k] for k in spans if k>=1),1),round(spans[2]+spans[3],1)] if title!='Hotfix 1' else ['—','—']))
    table(['东德组别','约 0–601 s','约 602–1,201 s','其后','任一 VP 风险≥2 秒数','至少两个 VP 同时风险≥2 秒数'],control)
    p('第三版东德基线前 601 秒占点已达 153 次，晚于第 800 帧却仅 11/45 个样本持有多数 VP，18/45 个样本完全没有 VP。Hotfix 1 对应为 23/47 和 10/47。训练后千秒占点达到 21.27，第 800 帧仍有 5 张图处于零 VP 点状态。控制点转换次数包含反复夺回，不能替代持有优势。两点同时高风险的累计窗口很短，不能把长期失守完全归因于路线预筛。')
    p('Arnhem 和 Angoville 的第三版基线仍然零中坦，首车窗口峰油 103 和 78。Crossing 的 91 次占点来自 3,876 秒长局，仅净胜 26 VP。两轮后各图均有中坦，但仍有 6 场负净 VP，Bayeux 在敌车压境时累计 273 帧无反坦克炮守卫。未能证明修复后可以稳定赢下东德对苏军。')
    p('以下按原生付款事件复查最终版本全部有效局。受保护的预览不进抽样统计。建成须有己方炮位和费用证据，弹幕须有匹配炮组的实际施放事件。')
    out=[]
    for path in ('base',*('round_%04d'%i for i in (1,2)),'candidate'):
        for f in sorted((d/path).glob('*/verified.json')):
            g=load(f)
            log=f.parent/str(len(g['attempts']))/'native.log'
            s=log.read_text('utf8')
            for t,rest in re.findall(r'CM (\S+) PURCHASE k=14 (.*)',s):
                fields=dict(re.findall(r'(\w+)=([^ ]+)',rest))
                tank=re.search(r'UNIT_SEEN t=(\S+) .* bp=panzer_iv_(?:command_)?squad_mp ',s)
                done=re.search(r'BUILD_DONE t=(\S+) tier=4 ',s)
                out.append([link(g['key'],R+str(log.relative_to(RUNS))),tank[1],done[1],t,
                       round(float(fields['mp']),2),round(float(fields['fu']),2),
                       round(float(fields['cap'])-float(fields['pop'])),g['actions']['lefh']['effective'],
                       g['actions']['barrage']['effective']])
    if out:
        table(['付款所在局','首中坦 s','T4 s','买炮 s','人力','燃料','空余人口','该局建成','该局弹幕生效'],out)
    else:
        p('本批无实际付款。')
    p('### 苏军确定性规避复核')
    trend=[]
    for title,records in inputs[1:]:
        for part in ('base','candidate'):
            group=[records['es0%d_%s'%(j,part)] for j in range(8)]
            c=sum((Counter(x['evade']) for x in group),Counter())
            acts=sum((Counter(x['actions']['evade']) for x in group),Counter())
            trend.append([title+' '+part,round(acts['opportunities']/8,2),round(acts['chosen']/8,2),
                round(acts['effective']/8,2),* [c[k] for k in ('arc','smg','smgAbove15','fort','any15')]])
    table(['组别','机会/局','选择/局','生效/局','弧内机会','近战机会','其中距离>15','工事机会','同班<15秒'],trend)
    p('## 6　模型联训与条件头验收')
    buf=[]
    for title,d,v in versions:
        for b in rounds(d):
            gs=b['games']
            def outcome(h,opp=None):
                group=[g for g in gs if g['host']==h and (not opp or g['opponent']==opp)]
                r=describe(group)
                return '%d/%d (%+.1f)'%(r['wins'],r['n'],r['dvp'])
            buf.append([link(title+str(b['round']),R+d.name+'/round_%04d/complete.json'%b['round']),
                round(b['seconds'],2),round(b['rollout_seconds'],2),round(b['seconds']-b['rollout_seconds'],2),
                sum(len(g['attempts']) for g in gs),outcome('soviet'),outcome('german'),outcome('german','soviet')])
    table(['轮次','总秒数','采集 s','更新等 s','重试','苏军混合对手','东德混合对手','东德对苏军'],buf)
    coverage=[]
    for title,d,v in versions:
        samples_by_side=[s for part,g in v['scores'].items() if part.startswith('round') for s in g.values()]
        def count(q):return sum(action_total(samples_by_side,k)[q]>0 for k in ACTIONS)
        moved=sum(any(m['action']==k and m['moved'] for m in v['moves']) for k in ACTIONS)
        eff=[k for k in ACTIONS if action_total(samples_by_side,k)[3]==0]
        games=[x for batch in rounds(d) for x in batch['games']]
        coverage.append([title,round(mean(b['seconds'] for b in v['updates']),2),count(0),moved,count(3),
            '、'.join(eff) or '无',sum(g['cmd_fail'] for g in games),sum(x['combat']['early_release'] for x in games)])
    table(['版本','均值 s/轮','有样本','权重变化','有实效','联训缺实效','命令失败','提前放行'],coverage)
    names=dict(soviet='苏军',german='东德',aef='美军',british='英军',west_german='西德')
    matchups=[]
    for h,opp in sorted({(g['host'],g['opponent']) for g in games}):
        part=describe([g for g in games if g['host']==h and g['opponent']==opp])
        matchups.append([names[h],names[opp],fmt([part['wins'],part['n']]),round(part['dvp'],3),
                         part['t4'],part['medium'],part['capture']])
    p('最终版本训练按对手拆分。各局来自探索策略，不能与确定性胜场合并。')
    table(['己方模型','专家 AI','胜局/局数','平均净 VP','T4','中坦','占点'],matchups)
    p('每版单独从相同父代扩展，版本间没有串接训练。离线验证逐头比较对应轮次前后的二进制权重，有样本才允许该行变化。下表为各版两轮后苏军在训练样本上的条件概率均值，以及同权重在 8 图确定性评估的选择数/机会数。')
    trends=[]
    for title,d,v in versions:
        tr=rounds(d)[-1]['updates']['soviet']['tactics']
        acts=v['scores']['candidate']['soviet']['actions']
        trends.append([title]+['%.3f，%d/%d'%(tr[k]['after'],acts[k][1],acts[k][0]) for k in ('evade','contact','finish','repair')])
    table(['版本','规避','遇敌','补刀','野外维修'],trends)
    p('上方的训练胜场均为 explore=1，括号内为平均净 VP。双边每轮各 10 局。以下仅统计最终版本。联训一栏顺序为机会、选择、下发、生效、中断。更新列是出现样本且权重字节变化的阵营轮次数。确定性列为实际生效次数，0 表示该组未观测到生效。')
    _,d,v=versions[-1]
    train=[s for part,g in v['scores'].items() if part.startswith('round') for s in g.values()]
    groups=[v['scores'][part][h] for part in ('base','candidate') for h in HOSTS]
    table(['条件头','两轮联训','更新','苏基线','东基线','苏两轮后','东两轮后'],[
       [k,fmt(action_total(train,k)),sum(m['moved'] for m in v['moves'] if m['action']==k)]+[s['actions'][k][3] for s in groups] for k in ACTIONS])
    for field,txt in [(0,'获得联训样本'),(3,'联训确认生效')]:
        missing=[k for k in ACTIONS if action_total(train,k)[field]==0]
        p(txt+'共 %d/24 项。'%(24-len(missing))+('本批未覆盖 '+ '、'.join(missing)+'。' if missing else ''))
    missing=[k for k in ACTIONS if action_total(groups,k)[3]==0]
    p('确定性两组共观察到 %d/24 项生效。'%(24-len(missing))+('未观察到 '+ '、'.join(missing)+'。' if missing else ''))
def side(h):
    return '苏军' if h=='soviet' else '东德'

def conclusion(versions):
    _,d,v=versions[-1]
    groups=[v['scores'][key][h] for key in ('base','candidate') for h in HOSTS]
    rates=[('基线' if i<2 else '两轮后')+side(HOSTS[i%2])+' %d/8（%+.3f）'%(g['wins'],g['dvp']) for i,g in enumerate(groups)]
    games_ok=all(g['wins']>=5 and g['dvp']>0 for g in groups)
    train=[s for part,g in v['scores'].items() if part.startswith('round') for s in g.values()]
    eff=sum(action_total(train,k)[3]>0 for k in ACTIONS)
    cnt=sum(action_total(train,k)[0]>0 for k in ACTIONS)
    sec=[round(b['seconds'],1) for b in v['updates']]
    p('# unified_1v1_v2 Hotfix 3　根因、修复与验收')
    p('**' + ('四组均达到本次胜场和净 VP 门槛。' if games_ok else '双边硬门槛尚未通过。')+'** '+ '，'.join(rates)+'。括号为平均净 VP。')
    p('最终状态见 '+link('逐项门槛',R+d.name+'/acceptance.json')+' 与 '+link('有效局审计',R+d.name+'/verified_hotfix3.json')+'。验收脚本单独判分，有效局校验成功不代表战力合格。')
    p('最终版每轮 20 局实测 '+ '、'.join(map(str,sec))+' 秒，平均 %.1f 秒。'%mean(sec)+
      '两轮联训有 %d/24 项取得样本，%d/24 项由回读确认生效。'%(cnt,eff)+
      '这个规模无法验证 23 轮以后的漂移和跨种子稳定性。未发布候选、未启动实时录制。')
    p('**核心诊断。** 直接冲突集中在沙包、遇敌转攻击抢占 CAP，以及指挥支援与常规生产争用预算。Hotfix 2 东德基线三场零中坦都没有买炮，首车窗口峰油均低于 120。训练中同时存在炮提前付款、反坦克守卫空窗和总部损失上升。规避刷屏包含过宽的机会集及逐轮概率饱和两部分。墙钟回退主要发生在启动和模拟过程。')
    p('**本轮结论。** 仅苏军两轮后通过。苏军两轮后 8 局规避 264 次机会、126 次选择、59 次确认生效，遇敌 70、补刀 8、野外维修 4 次确认生效。东德基线和两轮后分别 345、356 次占点，后半场持续控制 VP 的能力仍不足。两组确定性评估合计 23/24 项有确认效果，120 毫米重迫击炮只在联训确认生效。')
def checks(versions):
    trial=versions[-1][1]
    if (trial/'vp_trial/summary.json').exists():
        evidence=load(trial/'vp_trial/summary.json')
        p('## 7　固定权重的东德守点对照')
        p('第三版的前期占点次数已恢复，后段多数 VP 的持有比例仍低。追加一组只改变东德中后期目标优先级的对照，让有余力的近旁步兵守住仅有的 VP，并让支援武器更偏向已有步兵、缺少支援的点。两组各 8 图，不训练。逐对核对阵容、模型权重与生成的 SCAR 哈希，DLL 使用独立的 '+link('实验改动',D+'vp_trial/experimental/overlay.py')+'。'+link('启动条件',R+trial.name+'/vp_trial/start.json')+' 在开局前写入，记录见 '+link('16 局核验',R+trial.name+'/vp_trial/summary.json')+'。')
        cases=[]
        for tag,label in [('base','基线'),('candidate','两轮后')]:
            x=evidence['scores'][tag]
            keys=[k for k in evidence['details'] if k.endswith(tag)]
            lines=[(RUNS/evidence['details'][k]['file']).read_text('utf8') for k in keys]
            cases.append([label,fmt([x['wins'],x['n']]),x['dvp'],x['capture'],x['medium'],x['t4'],
                          fmt([x['majority'],x['zero'],x['late']]),sum(s.count('GYM_VP_HOLD ') for s in lines),x['cmd_fail']])
        table(['实验组','胜局','平均净 VP','占点','中坦','T4','后段多数/零/总样本','路由日志','命令失败'],cases)
        if not evidence['score_pass']:
            p('对照未达到双组胜率和分差条件，未采用该分支。已恢复并按指纹复核第三版的源文件和 Release 产物，'+link('恢复后重测',D+'vp_trial/restored_ctest.log')+' 两套各 3/3。对照结果不与正式验收局相加。由于世界种子未固定，不能从一次对照估算该项调整的独立胜率贡献。')
    p('## 8　来源、构建与隔离')
    table(['验证记录','入账局数','确认成功命令','命令失败','失败尝试重试','保护文件差异','结束进程'],[
      [link(tag+' '+d.name,R+d.name+'/verified_hotfix3.json'),v['games'],v['cmd_ok'],v['cmd_fail'],v['retries'],
        fmt([len(v['protected'][k+'_diff']) for k in ('historical','extended')]),fmt(v['processes'].values())] for tag,d,v in versions])
    for tag,d,v in versions:
        for error in sorted(d.glob('*/*/*/error.json')):
            p(tag+' '+link(str(error.relative_to(d)).replace(chr(92),'/'),R+str(error.relative_to(RUNS)))+' 为 '+load(error)['error']+'。失败尝试保留日志，未计入 PPO 或有效战绩。')
    p('首版 t0001s00_train/0 在自然终局后退出超时 10 秒，独立进程作业关闭，清理及进程清零检查后重试 /1。该次失败不能作为成功退出。各版有效局都逐局核对玩家席位、难度、阵容、权重、SCAR、回放阻断、原生指令、动作回读与退出证据。')
    _,d,v=versions[-1]
    p('更新核对覆盖每轮父权重、优化器、条件样本计数及逐行字节变化。动作顺序按 policy.ACTIONS。以下 KL 数字为四类原有决策之和或单个条件头最大值。')
    p('第三版首次原生回归在 joint_native 的兼容断言失败，见 '+link('首次记录',D+'initial_native_failure.log')+'。新增维修输入打开时不应仍强求分数等于旧头。现对输入关闭时保留逐值相等断言，另对三种非零组合分别验证精确分数与动作，重编后两套各 3/3 通过，Python 42/42 通过。')
    table(['轮次','阵营','epoch','总 KL','总锚点 KL','最大条件 KL'],
        [[b['round'],side(h),s['epochs']]+[round(s[k],6) for k in ('kl','anchor','peak')] for b in v['updates'] for h,s in b['updates'].items()])
    p('双版 Release 构建及原生测试见 '+link('构建记录',D+'build3.log')+'。Python 测试见 '+link('离线结果',D+'offline3.log')+'。原生梯度测试覆盖 24 个条件头、无样本冻结和低先验翻越选择阈值。离线可学习性不代替对局中的实际效果。')
    table(['文件','SHA-256'],[[link(folder.name+'/'+rel,'../hook/build/'+folder.name+'/'+rel),sha(folder/rel)]
       for folder in (BUILD,BUILD.parent/'realtime_unified_1v1_v2') for rel in ('bin/Release/coh2_fastsim_bridge.dll','Release/joint_ppo.exe')])
    p('保护核对按大小、修改时间和 SHA-256。'+link('末次检查',BASE+'guard_result.json')+' 对 337/337 与 405/405 的差异均为 0。每波启动前与结束时分别核查 Coh2Battle.exe 和 RelicCoH2.exe。最终文件清点见 '+link('隔离记录',D+'isolation_final.json')+'。')
    p('开工前已存在一次中断遗留的 4 个实例目录和 1 个采集目录，核对后清理了 8 个临时轨迹。temp.rec 为回放阻断目录。'+link('历史清理摘要',D+'stale.json')+' 保留了指纹。本任务未生成 .rec，训练目录内 .rec 与 .traj 均清零。实时版 demos 内原有 20261219_173753_soviet_interrupted_VP499-476.rec（85,104 字节）原样保留，其 SHA-256 为 5f65d6c703f7bcfb727576a7397aae8f91b15e951fa57751151a8a375fa95dd9。因此若按两个构建目录的全部历史文件计数，仍有 1 个旧回放。')
    p('复算入口均在 '+link('源码目录','../hook/unified_1v1_v2/')+'。diagnose3.py 复核历史评估，training3.py 对照训练，validate3.py 仅显式 --live 时启动，verify_hotfix3.py 与对应版本的源文件和 Release 指纹绑定，report3.py 汇总。所有改动限于 V2 源码和两套独立构建目录，另写本报告。')
def generate(names):
    versions=[(label,RUNS/n,load(RUNS/n/'verified_hotfix3.json')) for label,n in zip(('首版','第二版','第三版'),names)]
    conclusion(versions)
    historic()
    fix()
    league(versions)
    checks(versions)
    return '\n'.join(doc)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('runs',nargs=3)
    dest=ROOT/'multi_faction_team_audit/unified_1v1_v2_hotfix3.md'
    dest.write_text(generate(args.parse_args().runs),'utf8')
    print(dest)
