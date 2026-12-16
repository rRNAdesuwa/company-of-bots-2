"""Instrument only the opt-in generated SCAR. The frozen policy keeps its wire format."""
from pathlib import Path


def instrument(ext, reverse, audit, protect=False):
    if not (reverse or audit or protect):
        return ext

    def replace(old, new):
        nonlocal ext
        if ext.count(old) != 1:
            raise ValueError(f"Expected a single SCAR insertion point: {old}")
        ext = ext.replace(old, new)

    entry = "local function Gym_ExecCommands("
    replace(entry, f"local tactics = Gym_NewTactics({str(reverse).lower()}, {str(audit).lower()}, "
                   "Gym_ShortBP, Gym_EmitLog, suffix, Gym_ATContext)\n" + entry)
    if audit or protect:
        marker = '    local hLine = string.format('
        replace(marker, '    tactics.context(own_p,ownSqMap,tSec,pLines,upgSnare,bDoneMask)\n' + marker)
    if audit:
        marker = '        GYM_STATE.ended = true'
        replace(marker, marker + '\n        tactics.outcome(GYM_STATE.own_player)')
    # A pending segment still needs progress checks on policy ticks with no commands.
    replace('elseif cmdStr ~= nil and cmdStr ~= "" then', 'elseif cmdStr ~= nil then')
    replace('if cmdStr == nil or cmdStr == "" then return end',
            'if cmdStr == nil then return end\n'
            '    tactics.observe(own_p, ownSqMap, enSqMap)')
    if reverse:
        move = 'ok = pcall(Cmd_Move, sg, World_Pos(x, 0, z), false)'
        replace(move, 'ok = tactics.reverse(own_p, sq, sg, x, z, enSqMap, GYM_STATE.own_hq_pos)\n'
                      '                    if not ok then ' + move + ' end')
    success = 'if ok then GYM_STATE.cmds_ok = GYM_STATE.cmds_ok + 1'
    replace(success, success + '\n                tactics.issued(f,ownSqMap,enSqMap)')
    end = 'end\n\nlocal function CheckEnd()'
    replace(end, '    tactics.finish(ownSqMap)\n' + end)
    common = Path(__file__).with_name("anti_armor.scar").read_text("utf8") if audit or protect else ""
    if protect:
        common += "\n" + Path(__file__).with_name("anti_armor_guard.scar").read_text("utf8")
        replace(entry, 'local guard = Gym_ATGuard(tactics.at, Gym_EmitLog, Gym_Split, suffix)\n' + entry)
        marker = '    tactics.observe(own_p, ownSqMap, enSqMap)'
        replace(marker,marker + '\n    cmdStr = guard(cmdStr, own_p, ownSqMap, enSqMap, ptEntMap, GYM_STATE.own_hq_pos)')
    return common + "\n" + Path(__file__).with_suffix(".scar").read_text("utf8") + "\n" + ext
