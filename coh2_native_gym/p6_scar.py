"""P6-only SCAR composition. The old entry point and its output are untouched."""
import csv
import json
from p6_roster import gym, ROOT, hashed, need, validate

P6 = ROOT/'hook/p6'
CATALOG = P6/'catalog.csv'
EXT = ROOT/'rl_gym_ext.scar'


def catalog():
    need(hashed(CATALOG.read_bytes())=='c6af5c4d1989191744b3968e2a341d010a180a494dbd0a1cb1926a3a3ad9b916','P6 catalog')
    with CATALOG.open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    tables = {k:{} for k in ('SBP','EBP')}
    for r in rows:
        table = tables[r['type']]
        need(r['name'] not in table,'duplicate blueprint')
        table[r['name']] = dict(kind=r['kind'],role=int(r['role']),veh=int(r['veh']),
                                armor=None if r['armor']=='?' else float(r['armor']))
    need(sum(n.endswith('_mp') for n in tables['SBP'])==269,'SBP coverage')
    return tables


def preamble(d):
    lines=['P6_DIFFICULTY={'+','.join(d['levels'])+'}', 'P6_DIGEST='+json.dumps(d['digest']), 'P6_RACES={'+','.join(map(json.dumps,validate(d)))+'}']
    for typ, table in catalog().items():
        lines.append('P6_'+typ+'={')
        for name,r in table.items():
            armor = 'nil' if r['armor'] is None else str(r['armor'])
            lines.append(f'[{json.dumps(name)}]={{role={r["role"]},kind="{r["kind"]}",veh={r["veh"]},armor={armor}}},')
        lines.append('}')
    return '\n'.join(lines)+'\n'


def splice(text, first, last, value):
    i=text.index(first)
    return text[:i]+value+'\n'+text[text.index(last,i+len(first)):]


def build(path,d):
    races=validate(d)
    need(hashed(EXT.read_bytes())=='8801d2d084b1922c92addbe64c0f02ac173760fffe80df9a0df7188683630f89'
         and hashed(gym.BASE_SCAR.read_bytes())=='3a9597c248df3990860392360d0f2ee2b890d2dd03c6b816df7e6b2ab684823c'
         and gym.GYM_EXT_SCAR==EXT,'SCAR version')
    gym.build_gym_scar(path,d['host'],3,german_1v1=d['host']=='german')
    text=path.read_text('utf8')
    # Remove external command executor and polling, retain read-only observer.
    text=splice(text,'function PromoterCapability_FindSquadGroup(', 'function PromoterCapability_CommandBridge_Init()', '')
    text=text.replace('Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 5.0, 1000)','')
    text=splice(text,'        local humanOk, humanValue = pcall(Player_IsHuman, player)\n        if PROMOTER_CAPABILITY_SESSION_READ_ONLY',
                '        if tostring(config.starting_resources) == "high"', '''
        if index==1 then P6InitialSlots=P6VerifySlots() end
        PROMOTER_CAPABILITY_SESSION_DIFFICULTY[index]=(P6InitialSlots[Player_GetID(player)]~=nil)''')
    text=splice(text,'local function Gym_FindPlayers()', 'local function Gym_CacheMapPoints()', (P6/'seat.scar').read_text('utf8'))
    text=splice(text,'    local own_p, opp_p = Gym_FindPlayers()', '    -- Log starting entities', '''
    local own_p=Gym_FindPlayers()
    st.own_team=Player_GetTeam(own_p)
    st.own_hq_pos=Gym_FindHqPos(own_p)
    st.opp_hq_pos={x=-st.own_hq_pos.x,z=-st.own_hq_pos.z}
    Gym_CacheMapPoints()
    if math.abs(Player_GetResourceRate(own_p,RT_Fuel)*60-4)>0.02
        or PROMOTER_CAPABILITY_SESSION_FOG_OF_WAR~="standard"
        or PROMOTER_CAPABILITY_SESSION_STARTING_RESOURCES~="standard"
        or VPTicker_GetTeamTickers(0)~=500 or VPTicker_GetTeamTickers(1)~=500 then P6Fault("START") end
    Gym_EmitLog("P6_BOUND own="..st.ownPid.." digest="..P6_DIGEST)''')
    text=splice(text,'    local own_p = GYM_STATE.own_player\n    local opp_p', '    local tSec = World_GetGameTime()', '''
    local own_p=Gym_FindPlayers()
    local opp_p=nil''')
    text=splice(text,'    -- Visible enemy squads', '    local hLine = string.format(', '''
    local aLines,eLines,fortLines,enSqMap=P6ReadVisible(own_p)
    local pLines,ptEntMap=P6Points(own_p,ownSqMap)''')
    text=splice(text,'    local obsStr = table.concat(parts,', '    local callOk, cmdStr = pcall(Gym_Step', r'''
    for _,l in ipairs(aLines) do table.insert(parts,l) end
    for _,l in ipairs(fortLines) do table.insert(parts,l) end
    st.frames=st.frames+1
    local body=table.concat(parts,"\n")
    local obsStr=string.format("R6|%s|%d|%d|%d|%d|%d|%d|%d|%d|%d\n",P6_DIGEST,st.frames,
        table.getn(P6_RACES)/2,string.len(body),table.getn(bLines),table.getn(pLines),table.getn(sLines),
        table.getn(aLines),table.getn(eLines),table.getn(fortLines))..body''')
    text=splice(text,'if not GYM_SELFPLAY then\n    local single = Gym_NewSlot', '    local a, b = Gym_NewSlot', '')
    text=text[:text.index('    local a, b = Gym_NewSlot')]+'''
local single=Gym_NewSlot(GYM_OWN_FACTION,"")
Gym_Init,Gym_TickSafe,Gym_CheckAndNotifyEnd=single.init,single.safe,single.finish
'''
    # Remove unused auxiliary census and restrict status counts to team 0.
    text=splice(text,'function PromoterCapability_ObserverAux(', 'function PromoterCapability_IsEmbeddedObserver(', '')
    text=splice(text,'function PromoterCapability_NeutralizeEmbeddedObserver(', 'function PromoterCapability_RefreshSessionEvidence()', 
                'function PromoterCapability_NeutralizeEmbeddedObserver() error("FATAL_P6_OBSERVER") end')
    text=splice(text,'    local resourcesReady = (','function PromoterCapability_SessionTickers()', """
    if config.fog_of_war~="standard" or config.starting_resources~="standard" then error("FATAL_P6_FOW") end
    if pcall(FOW_Enable,true) then PROMOTER_CAPABILITY_SESSION_FOG_OF_WAR="standard" end
end""")
    changes=[
        ('tostring(SGroup_CountSpawned(Player_GetSquads(player)))',
         'tostring(Player_GetTeam(player)==0 and SGroup_CountSpawned(Player_GetSquads(player)) or 0)'),
        ('tostring(EGroup_CountSpawned(Player_GetEntities(player)))',
         'tostring(Player_GetTeam(player)==0 and EGroup_CountSpawned(Player_GetEntities(player)) or 0)'),
        ('    for _, l in ipairs(bLines)', '    table.insert(parts,P6Population())\n    for _, l in ipairs(bLines)'),
        ('            if op == "BUILD" then','''            local passed,allowed=pcall(Authorized,f,ownSqMap,ownEntMap,enSqMap,ptEntMap)
            if not passed or allowed~=true then
                st.ally_cmd_blocked=st.ally_cmd_blocked+1
                P6Fault("BLOCKED ally_cmd_blocked="..st.ally_cmd_blocked.." "..raw)
            end
            st.checked=st.checked+1
            if op == "BUILD" then'''),
        ('local pos, facing = Gym_FindBuildSpot(own_p, sg, ebp, GYM_STATE.own_hq_pos)',
         '''local pos, facing = Gym_FindBuildSpot(own_p, sg, ebp, GYM_STATE.own_hq_pos)
                            if pos == nil and GYM_OWN_FACTION == "german" and tier == 4 then
                                pos, facing = P6FindT4Spot(own_p, sg, ebp, GYM_STATE.own_hq_pos)
                            end'''),
        ('if ok then GYM_STATE.cmds_ok =','if ok then P6Confirm(f); GYM_STATE.cmds_ok ='),
        ('if GYM_AUDIT and GYM_STATE.cmds_fail <= 8 then','if GYM_STATE.cmds_fail <= 8 then'),
        ('if uidx == nil then uidx = 1 end','if uidx == nil then uidx = -1 end'),
        ('blocked,queue,setup))','blocked,queue,setup).."|"..tostring((P6_SBP[short] or {}).role or -1))'),
        ('local parts = { hLine,', 'local parts = { hLine,'),
        ('    if GYM_OPP_DIFF==3 and (not GYM_STATE.check_time','''    if GYM_OWN_FACTION=="german" then parts[2]=parts[2].."|0" end
    if GYM_OPP_DIFF==3 and (not GYM_STATE.check_time'''),
        ('            pcall(Gym_End, payload)','''            Gym_FindPlayers()
            Gym_EmitLog(string.format("P6_END frames=%d checked=%d ally_cmd_blocked=%d captures=%d unknown=%d",
                st.frames,st.checked,st.ally_cmd_blocked,st.captures,st.unknown))
            if Gym_End(payload)~="OK" then P6Fault("COMMIT") end'''),
        ('    if not ok then Gym_EmitLog("Gym_Tick ERR: " .. tostring(err)) end',
         '    if not ok then st.ended=true; Gym_EmitLog("FATAL_P6_TICK "..tostring(err)) end')]
    for old,new in changes:
        need(text.count(old)==1,old)
        text=text.replace(old,new)
    text=splice(text,'                    elseif x ~= nil and z ~= nil then\n                        ok = pcall(Cmd_AttackMove',
                '                    end\n                end\n            elseif op == "RET"', '')
    text=splice(text,'            elseif op == "SNARE" and GYM_OWN_FACTION', '            end\n\n            if ok then P6Confirm', '')
    need('AI_Enable(' not in text and 'pcall(AI_Enable' not in text and 'AI_SetDifficulty' not in text and
         'PromoterCapability_CommandBridge_Poll' not in text and len(races)==2*d['active_per_team'],'external writer')
    path.write_text(preamble(d)+(P6/'slots.scar').read_text('utf8')+'\n'+text,encoding='utf8',newline='\n')
    need(path.stat().st_size<1000000,'SCAR loader budget')

