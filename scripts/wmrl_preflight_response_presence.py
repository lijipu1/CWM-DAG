#!/usr/bin/env python3
"""Freeze regression and source-equivalence evidence for WM presence gradients."""
from pathlib import Path
import argparse,ast,hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_export_source import dependencies


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference','test-log','runtime-proof','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=a.code/'src/wmrl';reference=a.reference/'src/wmrl'
    if {p.name for p in source.glob('*.py')}!={p.name for p in reference.glob('*.py')}:raise ValueError('Complete model modules changed')
    unchanged=[]
    for p in source.glob('*.py'):
        if p.name=='action_response.py':continue
        if p.read_bytes()!=(reference/p.name).read_bytes():raise ValueError('Unexpected model change: '+p.name)
        unchanged.append(p.name)
    class RemoveOption(ast.NodeTransformer):
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and node.value.args and isinstance(node.value.args[0],ast.Constant) and node.value.args[0].value=='--response-presence-gradients':return None
            return self.generic_visit(node)
        def visit_If(self,node):
            if any(isinstance(v,ast.Attribute) and v.attr=='response_presence_gradients' for v in ast.walk(node.test)):return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            self.generic_visit(node)
            node.keywords=[k for k in node.keywords if not isinstance(k.value,ast.Attribute) or k.value.attr!='response_presence_gradients']
            return node
    trainer=a.code/'scripts/wmrl_adapt_action_dynamics.py';old_trainer=a.reference/'scripts/wmrl_adapt_action_dynamics.py'
    if ast.dump(RemoveOption().visit(ast.parse(trainer.read_text())))!=ast.dump(ast.parse(old_trainer.read_text())):raise ValueError('Unplanned training protocol change')
    text=a.test_log.read_text();match=re.search(r'6 passed in ([0-9.]+)s',text)
    if match is None or 'FAILED' in text:raise ValueError('All six regressions must pass')
    runtime=json.loads(a.runtime_proof.read_text())
    if runtime['status']!='complete' or runtime['frames_completed']!=1722:raise ValueError('Complete prior runtime proof required')
    if any(sha(p)!=h for p,h in runtime['source_sha256'].items()):raise ValueError('Runtime proof input changed')
    for name in unchanged:
        source_path=next((Path(p) for p in runtime['source_sha256'] if p.endswith('/src/wmrl/'+name)),None)
        if source_path is not None and source_path.read_bytes()!=(source/name).read_bytes():raise ValueError('Runtime module changed')
    files={trainer,old_trainer,Path(__file__).resolve(),ROOT/'scripts/wmrl_export_source.py',a.test_log,a.runtime_proof,*source.glob('*.py'),*reference.glob('*.py')}
    tests=[a.code/'tests'/n for n in ('test_wmrl_response_presence_gradients.py','test_wmrl_paired_path_common.py','test_wmrl_curriculum.py')]
    pending=list(tests);files.update(tests)
    while pending:
        for p in dependencies(pending.pop(),a.code)-files:files.add(p);pending.append(p)
    result=dict(status='complete',scope=__doc__,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.code,text=True).strip(),
        tests_passed=6,seconds=float(match[1]),unchanged_model_modules=sorted(unchanged),trainer_ast_equal_without_presence_option=True,
        actor_population_runtime_sources_byte_equal=True,full_training_started=False,actor_trained=False,joint_qualified=False,
        source_sha256={str(p):sha(p) for p in sorted(files)})
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))


if __name__=='__main__':main()
