"""Demand-tier signal plans and protected max-pressure benchmark support."""
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

from scripts.stage11_signal import PHASES, verify

GRID = tuple(product((3,4,5,6,8),(3,4,5,6),(15,22,30,40),(10,15,22,30),(1.5,2.,2.5,3.)))


def timing_xml(parameters, target):
    through_min,left_min,through_max,left_max,gap=parameters
    if parameters not in GRID:
        raise ValueError('Timing tuple outside preregistered grid')
    root=ET.Element('additional')
    tls=ET.SubElement(root,'tlLogic',id='82',type='actuated',programID='stage12_tuned',offset='0')
    ET.SubElement(tls,'param',key='max-gap',value=str(gap))
    for k,active in enumerate(PHASES):
        low,high=(through_min,through_max) if k%2==0 else (left_min,left_max)
        green=''.join('G' if i in active else 'r' for i in range(16))
        yellow=''.join('y' if i in active else 'r' for i in range(16))
        ET.SubElement(tls,'phase',duration=str(low),minDur=str(low),maxDur=str(high),state=green)
        ET.SubElement(tls,'phase',duration='3',state=yellow)
        ET.SubElement(tls,'phase',duration='1',state='r'*16)
    ET.ElementTree(root).write(target,encoding='utf-8',xml_declaration=True)


def phase_verification():
    result=verify()
    return dict(geometry_identical=result['geometry_identical'],
                intra_phase_conflicts=result['intra_phase_conflicts'],
                signal_sha256=result['signal_sha256'],yellow_s=3,all_red_s=1,
                reference='https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html')
