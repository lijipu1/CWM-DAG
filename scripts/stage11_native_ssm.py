"""Opt-in, verified SUMO history-cache compaction. No SUMO binary is edited."""
from pathlib import Path
import ctypes,json,os
import xml.etree.ElementTree as ET
from scripts.stage11_benchmark import ROOT,EVIDENCE,sha

MANIFEST=EVIDENCE/'ssm_source_audit/native_cache_verification.json'


def launch_environment():
    if not MANIFEST.exists():return {}
    info=json.loads(MANIFEST.read_text())
    assert info['passed'] and info['highflow_equivalence']['passed']
    for name,digest in info['inputs'].items():assert sha(name)==digest,name
    # glibc separates LD_PRELOAD entries on whitespace. /proc/self/cwd avoids
    # the USB mount's space without copying or modifying the installed library.
    assert Path.cwd()==ROOT
    return dict(LD_PRELOAD='/proc/self/cwd/outputs/stage11_trc_peak/ssm_runtime/compact_ssm.so',
                STAGE11_COMPACT_NATIVE_SSM='1')


def validate_command(command):
    enabled=os.environ.get('STAGE11_COMPACT_NATIVE_SSM')
    if enabled is None:return
    assert enabled=='1','Native cache compaction must use the audited enable value'
    assert MANIFEST.exists(),'Native cache experiment has not passed its paired audit'
    # These are the only consumers of full encounter history in SUMO 1.27.1.
    for key,allowed in (('--device.ssm.trajectories',('false','0')),
                        ('--device.ssm.exclude-conflict-types',('',))):
        if key in command:assert command[command.index(key)+1] in allowed,key
        for item in command:
            if item.startswith(key+'='):assert item.split('=',1)[1] in allowed,key
    for key in ('--route-files','-r','--additional-files','-a'):
        if key not in command:continue
        for name in command[command.index(key)+1].split(','):
            for node in ET.parse(name).getroot().iter('param'):
                option=node.get('key','')
                if option in ('device.ssm.trajectories','has.ssm.device.trajectories'):
                    assert node.get('value') in ('false','0')
                if option=='device.ssm.exclude-conflict-types':assert not node.get('value')


def counter():
    if os.environ.get('STAGE11_COMPACT_NATIVE_SSM')!='1':return None
    fn=ctypes.CDLL(None).stage11_ssm_compaction_calls
    fn.restype=ctypes.c_ulonglong
    return int(fn())
