"""Run the full Stage 1-9 changed-test scope plus shared CGC regression guards."""
from pathlib import Path
import sys,subprocess,shutil,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import EVIDENCE,write

def main():
    clone=ROOT/'.runtime_tmp/stage9_tests';tmp=ROOT/'.runtime_tmp/stage9_testtmp'
    files=subprocess.check_output(['git','diff','--name-only','0ee01f6^','HEAD','--','tests'],cwd=ROOT,text=True).splitlines()
    files+=['tests/test_stage9_trc_baselines.py']+[str(p.relative_to(ROOT)) for p in ROOT.glob('tests/test_cgc_*.py')]+['tests/test_native_cgc_course.py','tests/test_native_hold_handback.py']
    files=sorted(set(files));assert len(files)==21
    write(EVIDENCE/'tests_stage1_9_manifest.json',{'scope':'Every test file added or modified from the Stage 1 implementation commit through frozen Stage 8 HEAD, Stage 9 tests, and shared CGC/native-handback guards. Other historical artifact-generation suites are reported separately.','baseline_range':'0ee01f6^..c0c388036fa988e02dead5e40d663d5584ea177c','files':files,'original_tests_modified':False})
    # Restore only the disposable test copy after legacy generators changed it.
    archive=subprocess.Popen(['git','archive','HEAD'],cwd=ROOT,stdout=subprocess.PIPE)
    subprocess.run(['tar','-x','-C',str(clone)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
    extra=list(ROOT.glob('scripts/stage9*.py'))+[ROOT/'src/baselines/rl_marl_baselines.py',ROOT/'src/baselines/trc_sota_controllers.py',ROOT/'tests/test_stage9_trc_baselines.py']
    for p in extra:shutil.copy2(p,clone/p.relative_to(ROOT))
    cmd=['bwrap','--ro-bind','/','/','--bind',str(clone),str(clone)]
    for rel in ('weights','training_assets','outputs/stage2_scorer','outputs/stage8_official_validation','outputs/stage9_trc_benchmark'):
        cmd+=['--ro-bind',str(ROOT/rel),str(clone/rel)]
    cmd+=['--bind',str(tmp),'/tmp','--dev-bind','/dev','/dev','--proc','/proc','--chdir',str(clone)]
    for k,v in {'PYTHONPATH':str(ROOT/'.runtime_tmp/stage9_deps'),'PATH':str(ROOT/'.runtime_tmp/stage9_deps/sumo/bin')+':'+os.environ['PATH'],'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','TMPDIR':'/tmp'}.items():cmd+=['--setenv',k,v]
    cmd+=[sys.executable,'-m','pytest','-q','--junitxml=stage9_scoped_units.xml']+files
    result=subprocess.run(cmd)
    shutil.copy2(clone/'stage9_scoped_units.xml',EVIDENCE/'tests_stage1_9.xml')
    raise SystemExit(result.returncode)
if __name__=='__main__':main()
