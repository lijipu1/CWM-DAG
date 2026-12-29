"""Add a protected actuated TLS without rebuilding any road geometry."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/sumo/chongqing_full.net.xml'
TARGET = ROOT / 'data/sumo/chongqing_full_signal82.net.xml'
PHASES = ((0, 1, 2, 8, 9, 10), (0, 3, 8, 11),
          (4, 5, 6, 12, 13, 14), (4, 7, 12, 15))


def verify(source=SOURCE, target=TARGET):
    a, b = ET.parse(source).getroot(), ET.parse(target).getroot()
    assert [ET.tostring(e) for e in a.findall('edge')] == [ET.tostring(e) for e in b.findall('edge')]
    ja, jb = a.find("junction[@id='82']"), b.find("junction[@id='82']")
    assert jb.get('type') == 'traffic_light'
    assert {k:v for k,v in ja.attrib.items() if k != 'type'} == {k:v for k,v in jb.attrib.items() if k != 'type'}
    assert [ET.tostring(x) for x in ja] == [ET.tostring(x) for x in jb]
    ac, bc = a.findall('connection'), b.findall('connection')
    assert len(ac) == len(bc)
    links = {}
    for x, y in zip(ac, bc):
        assert x.attrib == {k:v for k,v in y.attrib.items() if k not in ('tl', 'linkIndex')}
        if y.get('tl') == '82':
            links[int(y.get('linkIndex'))] = dict(y.attrib)
    assert set(links) == set(range(16))
    for i,lane in enumerate(ja.get('incLanes').split()):
        assert links[i]['from']+'_'+links[i]['fromLane']==lane
    requests = {int(x.get('index')): x.get('foes')[::-1] for x in jb}
    tls = b.find("tlLogic[@id='82']")
    assert tls.get('type') == 'actuated'
    phases = list(tls.findall('phase'))
    assert len(phases) == 8
    for k, active in enumerate(PHASES):
        for i in active:
            for j in active:
                assert requests[i][j] == '0', (k, i, j)
        assert phases[2*k].get('state') == ''.join('G' if i in active else 'r' for i in range(16))
        assert phases[2*k+1].get('state') == ''.join('y' if i in active else 'r' for i in range(16))
    return dict(geometry_identical=True, intra_phase_conflicts=0, links=links,
                phases=[p.attrib for p in phases],
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                signal_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                calibration='Prespecified protected phase bounds; native SUMO gap actuation. No outcome-based tuning.',
                reference='https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html')


def build():
    text = SOURCE.read_text()
    root = ET.fromstring(text)
    incoming = root.find("junction[@id='82']").get('incLanes').split()
    for conn in root.findall('connection'):
        lane = conn.get('from') + '_' + conn.get('fromLane')
        if lane not in incoming:
            continue
        index = incoming.index(lane)
        # Only the incoming connections get signals, never the internal geometry.
        old = next(line for line in text.splitlines() if '<connection ' in line
                   and all(f'{k}="{v}"' in line for k,v in conn.attrib.items()))
        text = text.replace(old, old.replace('/>', f' tl="82" linkIndex="{index}"/>'), 1)
    text = text.replace('<junction id="82" type="priority"', '<junction id="82" type="traffic_light"', 1)
    lines = ['    <tlLogic id="82" type="actuated" programID="stage11_protected" offset="0">']
    for k, active in enumerate(PHASES):
        lo, hi = (8, 28) if k % 2 == 0 else (6, 18)
        green = ''.join('G' if i in active else 'r' for i in range(16))
        yellow = ''.join('y' if i in active else 'r' for i in range(16))
        lines += [f'        <phase duration="{lo}" minDur="{lo}" maxDur="{hi}" state="{green}"/>',
                  f'        <phase duration="3" state="{yellow}"/>']
    lines += ['    </tlLogic>', '']
    start = text.index('    <junction ')
    text = text[:start] + '\n'.join(lines) + text[start:]
    if TARGET.exists():
        assert TARGET.read_text() == text, 'Refuse to replace an existing different signal net'
    else:
        TARGET.write_text(text)
    report = verify()
    out = ROOT/'stage11_evidence/signal_verification.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
