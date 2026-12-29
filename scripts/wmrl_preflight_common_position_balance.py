#!/usr/bin/env python3
"""Verify a training-only complete-model gradient-balancing candidate."""
from pathlib import Path
import argparse,ast,hashlib,json


class OriginalTraining(ast.NodeTransformer):
    def visit_FunctionDef(self,node):
        if node.name in ('common_position_task_values','balance_common_position_gradients'):return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if any(isinstance(v,ast.Constant) and v.value=='--balance-common-position-gradients' for v in ast.walk(node)):return None
        return self.generic_visit(node)
    def visit_If(self,node):
        if any(isinstance(v,ast.Attribute) and v.attr=='balance_common_position_gradients' for v in ast.walk(node.test)):
            return [self.visit(v) for v in node.orelse]
        return self.generic_visit(node)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference-code','reference-preflight','gradient-evidence','tests-log','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.reference_preflight);diagnostic=load(a.gradient_evidence)
    if proof['status']!='complete' or diagnostic['status']!='complete':raise ValueError('Complete original proofs required')
    for d in (proof,diagnostic):
        if any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Frozen preceding evidence changed')
    if diagnostic['summary']['batches']!=8 or diagnostic['model_updated']:raise ValueError('Original complete read-only diagnostic required')
    log=a.tests_log.read_text()
    if '6 passed' not in log or ' failed' in log or 'ERROR' in log:raise ValueError('Six complete regression tests required')
    old=a.reference_code/'scripts/wmrl_adapt_action_dynamics.py';new=a.code/'scripts/wmrl_adapt_action_dynamics.py'
    left=ast.parse(old.read_text());right=OriginalTraining().visit(ast.parse(new.read_text()))
    if ast.dump(left,include_attributes=False)!=ast.dump(right,include_attributes=False):raise ValueError('Original complete trainer changed beyond the explicit option')
    files=[Path(__file__).resolve(),a.reference_preflight,a.gradient_evidence,a.tests_log,old,new,
           a.code/'tests/test_wmrl_common_position_balance.py',a.code/'tests/test_wmrl_response_optimization.py']
    models=sorted((a.reference_code/'src/wmrl').glob('*.py'))
    if {p.name for p in models}!={p.name for p in (a.code/'src/wmrl').glob('*.py')}:raise ValueError('Complete model modules differ')
    for p in models:
        q=a.code/'src/wmrl'/p.name
        if p.read_bytes()!=q.read_bytes():raise ValueError('Forward/model/objective source changed: '+p.name)
        files.extend([p,q])
    for rel in ('src/control/conflict_gap_controller.py','data/metadata/movement_map.json',
                'data/metadata/junction_82_conflict_zones.json','data/sumo/chongqing_full.net.xml'):
        p=a.reference_code/rel;q=a.code/rel
        if p.read_bytes()!=q.read_bytes():raise ValueError('Deployment/safety inputs changed')
        files.extend([p,q])
    result=dict(status='complete',scope=__doc__,tests_passed=6,full_original_trainer_ast_preserved=True,
        unchanged_full_model_modules=len(models),all_forward_and_scored_objectives_byte_unchanged=True,
        original_deployment_preflight_preserved=True,actual_trained_candidate_runtime_tested=False,
        source_sha256={str(p.resolve()):sha(p) for p in files},actor_trained=False,joint_qualified=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))


if __name__=='__main__':main()
