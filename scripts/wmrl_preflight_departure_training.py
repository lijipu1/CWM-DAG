#!/usr/bin/env python3
"""Verify the isolated trainability control without changing model inference."""
from pathlib import Path
import argparse,ast,hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_export_source import dependencies


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference','test-log','runtime-proof','gradient-proof','reference-tests','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=a.code/'src/wmrl';reference=a.reference/'src/wmrl'
    if {p.name for p in source.glob('*.py')}!={p.name for p in reference.glob('*.py')}:raise ValueError('Complete module inventory changed')
    unchanged=[]
    for p in source.glob('*.py'):
        if p.read_bytes()!=(reference/p.name).read_bytes():raise ValueError('Model inference changed: '+p.name)
        unchanged.append(p.name)
    class RemoveOption(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if node.name=='mask_joint_departure_graph_gradients':return None
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and node.value.args and isinstance(node.value.args[0],ast.Constant) and node.value.args[0].value=='--joint-departure-graph':return None
            return self.generic_visit(node)
        def visit_If(self,node):
            if any(isinstance(v,ast.Attribute) and v.attr=='joint_departure_graph' for v in ast.walk(node.test)):return None
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if any(isinstance(v,ast.Name) and v.id in ('joint_mask','frozen_columns') for v in node.targets):return None
            return self.generic_visit(node)
        def visit_Name(self,node):
            if node.id=='joint_mask':node.id='mask_joint_hdv_graph_gradients'
            if node.id=='frozen_columns':return ast.parse('[0,1,4]',mode='eval').body
            return node
        def visit_Constant(self,node):
            if node.value=='Frozen conditional-amplitude/event correction changed':node.value='Frozen ICV/departure correction changed'
            return node
    trainer=a.code/'scripts/wmrl_adapt_action_dynamics.py';old_trainer=a.reference/'scripts/wmrl_adapt_action_dynamics.py'
    if ast.dump(RemoveOption().visit(ast.parse(trainer.read_text())))!=ast.dump(ast.parse(old_trainer.read_text())):
        raise ValueError('Unexpected optimizer/objective/sampling/selector change')
    log=a.test_log.read_text();match=re.search(r'6 passed in ([0-9.]+)s',log)
    if not match or 'FAILED' in log:raise ValueError('All six gradient/optimizer regressions must pass')
    runtime=json.loads(a.runtime_proof.read_text());gradient=json.loads(a.gradient_proof.read_text());prior=json.loads(a.reference_tests.read_text())
    for d in (runtime,gradient,prior):
        if d['status']!='complete' or any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Prerequisite proof incomplete or changed')
    if runtime['frames_completed']!=1722 or len(gradient['batches'])!=8:raise ValueError('Complete evidence population required')
    if prior['tests_passed']!=7 or not prior['prediction_labels_fit_statistics_ast_equal']:raise ValueError('Existing paired-target-only change requires its prediction-equivalence proof')
    for name in unchanged:
        if name not in prior['unchanged_model_modules']:continue
        p=next((Path(p) for p in runtime['source_sha256'] if p.endswith('/src/wmrl/'+name)),None)
        if p is not None and p.read_bytes()!=(source/name).read_bytes():raise ValueError('Existing runtime proof cannot cover this change')
    files={trainer,old_trainer,Path(__file__).resolve(),ROOT/'scripts/wmrl_export_source.py',a.test_log,a.runtime_proof,a.gradient_proof,a.reference_tests,*source.glob('*.py'),*reference.glob('*.py')}
    tests=[a.code/'tests'/n for n in ('test_wmrl_joint_departure_graph.py','test_wmrl_joint_hdv_graph.py','test_wmrl_frozen_gradient_clipping.py')]
    pending=list(tests);files.update(tests)
    while pending:
        for p in dependencies(pending.pop(),a.code)-files:files.add(p);pending.append(p)
    result=dict(status='complete',scope=__doc__,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.code,text=True).strip(),
        tests_passed=6,seconds=float(match[1]),unchanged_model_modules=sorted(unchanged),trainer_ast_equal_without_trainability_option=True,
        actor_population_runtime_sources_byte_equal=True,full_training_started=False,actor_trained=False,joint_qualified=False,
        local_gradient_summary=gradient['summary'],local_mean_position_improved=False,
        source_sha256={str(p):sha(p) for p in sorted(files)})
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','local_gradient_summary')}))


if __name__=='__main__':main()
