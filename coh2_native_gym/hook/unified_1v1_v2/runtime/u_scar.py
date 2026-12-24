"""RosterV1 composition and Lua compiler preview."""
import json
from u_roster import gym, ROOT, hashed, need, validate

P5 = ROOT/'hook/p5'
CATALOG = ROOT/'config/units.json'
EXT = ROOT/'rl_gym_ext.scar'


def catalog():
    tables = json.loads(CATALOG.read_text("utf8"))
    need(sum(n.endswith('_mp') for n in tables['SBP'])==269,'SBP coverage')
    return tables


def preamble(d):
    lines=['P5_DIGEST='+json.dumps(d['digest']), 'P5_RACES={'+','.join(map(json.dumps,validate(d)))+'}']
    for typ, table in catalog().items():
        lines.append('P5_'+typ+'={')
        for name,r in table.items():
            armor = 'nil' if r['armor'] is None else str(r['armor'])
            lines.append(f'[{json.dumps(name)}]={{role={r["role"]},kind="{r["kind"]}",veh={r["veh"]},armor={armor}}},')
        lines.append('}')
    return '\n'.join(lines)+'\n'


def splice(text, first, last, value):
    i=text.index(first)
    return text[:i]+value+'\n'+text[text.index(last,i+len(first)):]


def build(path, d):
    """Live composition always requires personal inventory and both archive checks."""
    from bridge import bridge
    from weapons import priors
    track = bridge()
    text = _render(d, track, priors())
    path.write_text(text, encoding="utf8", newline="\n")


def syntax_preview(d):
    """Non-deployable compiler input. No user records, game files or engine commands."""
    from bridge import _components
    return 'error("offline syntax check")\n' + _render(d, _components("{}"), "local profiles={}\n")


def _render(d, track, profiles):
    races=validate(d)
    need(hashed(EXT.read_text('utf8').encode())=='8801d2d084b1922c92addbe64c0f02ac173760fffe80df9a0df7188683630f89'
         and hashed(gym.BASE_SCAR.read_text('utf8').encode())=='f369b24f3618f7fb512a0dae3d0df86dc3c62e50d7291dcfe291ed02665d1158'
         and gym.GYM_EXT_SCAR==EXT,'SCAR version')
    need(not d["legacy"], "U1V2 only")
    text = gym.gym_scar(d["host"], 3, german_1v1=d["host"] == "german")
    # Remove external command executor and polling, retain read-only observer.
    text=splice(text,'function PromoterCapability_FindSquadGroup(', 'function PromoterCapability_CommandBridge_Init()', '')
    text=text.replace('Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 5.0, 1000)','')
    text=splice(text,'        local humanOk, humanValue = pcall(Player_IsHuman, player)\n        if PROMOTER_CAPABILITY_SESSION_READ_ONLY',
                '        if tostring(config.starting_resources) == "high"', '''
        local human=Player_IsHuman(player)
        PROMOTER_CAPABILITY_SESSION_DIFFICULTY[index]=(AI_IsAIPlayer(player)==(not human)
            and AI_IsEnabled(player)==(not human) and AI_GetDifficulty(player)==(human and 0 or 3))''')
    text=splice(text,'local function Gym_FindPlayers()', 'local function Gym_CacheMapPoints()', (P5/'seat.scar').read_text('utf8'))
    text=splice(text,'    local own_p, opp_p = Gym_FindPlayers()', '    -- Log starting entities', '''
    local own_p=Gym_FindPlayers()
    st.own_team=Player_GetTeam(own_p)
    st.own_hq_pos=Gym_FindHqPos(own_p)
    st.opp_hq_pos={x=-st.own_hq_pos.x,z=-st.own_hq_pos.z}
    Gym_CacheMapPoints()
    if math.abs(Player_GetResourceRate(own_p,RT_Fuel)*60-4)>0.02
        or PROMOTER_CAPABILITY_SESSION_FOG_OF_WAR~="standard"
        or PROMOTER_CAPABILITY_SESSION_STARTING_RESOURCES~="standard"
        or VPTicker_GetTeamTickers(0)~=500 or VPTicker_GetTeamTickers(1)~=500 then P5Fault("START") end
    Gym_EmitLog("P5_BOUND own="..st.ownPid.." digest="..P5_DIGEST)''')
    text=splice(text,'    local own_p = GYM_STATE.own_player\n    local opp_p', '    local tSec = World_GetGameTime()', '''
    local own_p=Gym_FindPlayers()
    local opp_p=nil''')
    text=splice(text,'    -- Visible enemy squads', '    local hLine = string.format(', '''
    local aLines,eLines,fortLines,enSqMap=P5ReadVisible(own_p)
    local pLines,ptEntMap=P5Points(own_p,ownSqMap)''')
    text=splice(text,'    local obsStr = table.concat(parts,', '    local callOk, cmdStr = pcall(Gym_Step', r'''
    for _,l in ipairs(aLines) do table.insert(parts,l) end
    for _,l in ipairs(fortLines) do table.insert(parts,l) end
    st.frames=st.frames+1
    local body=table.concat(parts,"\n")
    local obsStr=string.format("R1|%s|%d|%d|%d|%d|%d|%d|%d|%d|%d\n",P5_DIGEST,st.frames,
        table.getn(P5_RACES)/2,string.len(body),table.getn(bLines),table.getn(pLines),table.getn(sLines),
        table.getn(aLines),table.getn(eLines),table.getn(fortLines))..body''')
    text=splice(text,'if not GYM_SELFPLAY then\n    local single = Gym_NewSlot', '    local a, b = Gym_NewSlot', '')
    text=text[:text.index('    local a, b = Gym_NewSlot')]+'''
local single=Gym_NewSlot(GYM_OWN_FACTION,"")
Gym_Init,Gym_TickSafe,Gym_CheckAndNotifyEnd=single.init,single.safe,single.finish
'''
    changes=[
        ('            if op == "BUILD" then','''            local passed,allowed=pcall(Authorized,f,ownSqMap,ownEntMap,enSqMap,ptEntMap)
            if not passed or allowed~=true then
                st.ally_cmd_blocked=st.ally_cmd_blocked+1
                P5Fault("BLOCKED ally_cmd_blocked="..st.ally_cmd_blocked.." "..raw)
            end
            st.checked=st.checked+1
            if op == "BUILD" then'''),
        ('local pos, facing = Gym_FindBuildSpot(own_p, sg, ebp, GYM_STATE.own_hq_pos)',
         '''local pos, facing = Gym_FindBuildSpot(own_p, sg, ebp, GYM_STATE.own_hq_pos)
                            if pos == nil and GYM_OWN_FACTION == "german" and tier == 4 then
                                pos, facing = P5FindT4Spot(own_p, sg, ebp, GYM_STATE.own_hq_pos)
                            end'''),
        ('if ok then GYM_STATE.cmds_ok =','if ok then P5Confirm(f); GYM_STATE.cmds_ok ='),
        ('if GYM_AUDIT and GYM_STATE.cmds_fail <= 8 then','if GYM_STATE.cmds_fail <= 8 then'),
        ('if uidx == nil then uidx = 1 end','if uidx == nil then uidx = -1 end'),
        ('blocked,queue,setup))','blocked,queue,setup).."|"..tostring((P5_SBP[short] or {}).role or -1))'),
        ('local parts = { hLine,', 'local parts = { hLine,'),
        ('    if GYM_OPP_DIFF==3 and (not GYM_STATE.check_time','''    if GYM_OWN_FACTION=="german" then parts[2]=parts[2].."|0" end
    if GYM_OPP_DIFF==3 and (not GYM_STATE.check_time'''),
        ('            pcall(Gym_End, payload)','''            Gym_FindPlayers()
            Gym_EmitLog(string.format("P5_END frames=%d checked=%d ally_cmd_blocked=%d captures=%d unknown=%d",
                st.frames,st.checked,st.ally_cmd_blocked,st.captures,st.unknown))
            if Gym_End(payload)~="OK" then P5Fault("COMMIT") end'''),
        ('    if not ok then Gym_EmitLog("Gym_Tick ERR: " .. tostring(err)) end',
         '    if not ok then st.ended=true; Gym_EmitLog("FATAL_P5_TICK "..tostring(err)) end')]
    for old,new in changes:
        need(text.count(old)==1,old)
        text=text.replace(old,new)
    text=splice(text,'                    elseif x ~= nil and z ~= nil then\n                        ok = pcall(Cmd_AttackMove',
                '                    end\n                end\n            elseif op == "RET"', '')
    text=splice(text,'            elseif op == "SNARE" and GYM_OWN_FACTION', '            end\n\n            if ok then P5Confirm', '')
    need('AI_Enable(' not in text and 'pcall(AI_Enable' not in text and 'AI_SetDifficulty' not in text and
         'PromoterCapability_CommandBridge_Poll' not in text and len(races)==2*d['active_per_team'],'external writer')
    from scar import instrument
    text = preamble(d) + instrument(text, track, profiles)
    need(len(text.encode("utf8")) < 1000000, "SCAR loader budget")
    return text
