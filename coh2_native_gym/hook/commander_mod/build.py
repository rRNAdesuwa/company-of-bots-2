"""Build two local VP experiments. No inventory, RGD or copied game code in either archive."""
import os, subprocess
import tempfile
from sga import HERE, ROOT, Sga, require, save, sha

BIN = ROOT/'game/Archive.exe'
GUID = {'A':'4c5f5631bab34b4091ce5a5dbc3cc562', 'B':'6db474b2f19446cb83abad163ecc922f'}
NAME = {'A':'cm_fair_vp', 'B':'cm_pair_vp'}
MASK = 'skin_pack + vehicle_decal + fatality'
VERSION = 'cm3'


def sources(phase, *, overlay=False):
    """Private loose compatibility variant keeps the engine's hardwired VP key."""
    name = NAME[phase]
    win = 'victorypointplusannihilate' if overlay else name
    rule = 'victory_point' if overlay else name
    label = 'Fair' if phase == 'A' else 'Paired research'
    info = f'''hidden = false
name = "Local VP / {label} / {VERSION}"
description = "Fixed 1v1 VP rules with commander and bulletin categories closed."
dependencies = {{}}
'''
    options = ',\n'.join('  { fe_name = "'+str(n)+'", value = '+str(n)+
                            (', default = true' if n == 500 else '')+' }' for n in (250,500,1000))
    config = f'''name = "{rule}"
fe_name = "Local VP / {label} / {VERSION}"
scar_file = "DATA:scar/winconditions/{name}.scar"
permitted_categories = {MASK}
score_display = vp_ticker
show_time = true
requires_vp_ticker = true
fe_option_name = "Tickets"
options = {{
{options}
}}
'''
    wrapper = f'''import("WinConditions/VictoryPointPlusAnnihilate.scar")
CM_RULE_COUNT = (CM_RULE_COUNT or 0) + 1
CM_RULE_ID = "{GUID[phase]}_{VERSION}"
function CM_Confirm()
    CM_RULE_OPTION = Setup_GetWinConditionOption()
    print("CM_RULE " .. CM_RULE_ID .. " count=" .. tostring(CM_RULE_COUNT) .. " option=" .. tostring(CM_RULE_OPTION))
end
Scar_AddInit(CM_Confirm)
'''
    if phase == 'B':
        wrapper += (HERE/'pair.scar').read_text('utf8')
    return {f'info/{GUID[phase]}.info':info, f'data/game/winconditions/{win}.win':config,
            f'data/scar/winconditions/{name}.scar':wrapper}


def build(phase):
    files = sources(phase)
    drives = ('data','info')
    dest = HERE/(NAME[phase]+'.sga')
    require(not dest.is_symlink() and (not dest.exists() or dest.stat().st_nlink==1), 'unsafe archive')
    with tempfile.TemporaryDirectory(dir=HERE,prefix='pack_') as tmp:
        work = HERE/tmp
        recipe = [f'Archive name="{NAME[phase]}" blocksize="65536"']
        for drive in drives:
            recipe.extend([f'TOCStart name="{drive}" alias="{drive}" path="" relativeroot="{drive}"',
                           'FileSettingsStart defverification="crc" defcompression="buffer_compress"',
                           'FileSettingsEnd'])
            for path,body in files.items():
                if path.startswith(drive+'/'):
                    target = work/path
                    target.parent.mkdir(exist_ok=True, parents=True)
                    target.write_bytes(body.encode('utf8'))
                    os.utime(target, (1700000000,1700000000))
                    recipe.append(str(target.relative_to(work/drive)))
            recipe.append('TOCEnd')
        (work/'archive.txt').write_text('\n'.join(recipe)+'\n', 'ascii')
        def archive(*args):
            p = subprocess.run([str(BIN),'-a',dest.name,*args], cwd=work, timeout=20,
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            require(p.returncode==0, (p.stdout+p.stderr).decode('utf8','replace')[:1500])
            return p.stdout.decode('utf8','replace').splitlines()[1:]
        archive('-c','archive.txt','-r',str(work),'-v')
        crc = archive('-t','-v')
        package = Sga(work/dest.name)
        require(package.drives == list(drives) and len(package.index)==len(files), 'TOC')
        for key,value in files.items():
            require(package.read(key.split('/',1)[1])==value.encode('utf8'), 'roundtrip '+key)
        package.path.replace(dest)
        report = dict(tool_sha256=sha(BIN), pack_sha256=sha(dest), crc=crc, version=VERSION,
                      guid=GUID[phase], name=NAME[phase], mask=MASK, paths=list(files),
                      definition=recipe)
        save('build_'+phase+'.json',report)
        print(dest.name, dest.stat().st_size, report['pack_sha256'])
        return report


if __name__=='__main__':
    build('A')
    if (HERE/'pair.scar').is_file():
        build('B')
