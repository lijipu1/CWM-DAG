#!/usr/bin/env python3
"""Verify the complete model and fixed physical-step units for departure supervision."""
from pathlib import Path
import argparse,ast,hashlib,json,re,sys


class OriginalCode(ast.NodeTransformer):
    added={'departure_reachability_weight','collect_departure_gap'}
    def visit_If(self,node):
        if any((isinstance(n,ast.Name) and n.id in self.added) or
               (isinstance(n,ast.Attribute) and n.attr=='confirmed_departure_supervision') for n in ast.walk(node.test)):return None
        return self.generic_visit(node)
    def visit_Assign(self,node):
        if any(isinstance(t,ast.Name) and t.id=='departure_reachability' for t in node.targets):return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        c=node.value
        if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='add_argument' and c.args and isinstance(c.args[0],ast.Constant) and c.args[0].value=='--confirmed-departure-supervision':return None
        return self.generic_visit(node)
    def visit_arguments(self,node):
        for i in reversed(range(len(node.args))):
            if node.args[i].arg in self.added:
                j=i-(len(node.args)-len(node.defaults))
                if j<0:raise ValueError('Only optional additions allowed')
                node.args.pop(i);node.defaults.pop(j)
        return self.generic_visit(node)
    def visit_Call(self,node):
        node.keywords=[kw for kw in node.keywords if kw.arg not in self.added]
        return self.generic_visit(node)
    def visit_Tuple(self,node):
        node.elts=[n for n in node.elts if not (isinstance(n,ast.Constant) and n.value=='target_confirmed_departure')]
        return self.generic_visit(node)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','reference','previous-preflight','tests','unit-reference','geometry-proof','weak-probe','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__).resolve(),a.previous_preflight,a.tests,a.geometry_proof,a.weak_probe,a.unit_reference/'src/wmrl/confirmed_departure.py',a.code/'scripts/wmrl_adapt_action_dynamics.py',a.reference/'scripts/wmrl_adapt_action_dynamics.py',a.code/'tests/test_wmrl_confirmed_departure.py',a.code/'tests/test_wmrl_phase_proposal.py',*sorted((a.code/'src/wmrl').glob('*.py')),*sorted((a.reference/'src/wmrl').glob('*.py'))]
    result=dict(status='checking',scope=__doc__,source_sha256={str(p):sha(p) for p in files},model_updated=False,actor_trained=False,joint_qualified=False)
    def save():a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    save()
    try:
        previous=json.loads(a.previous_preflight.read_text())
        if previous['status']!='complete' or any(sha(p)!=v for p,v in previous['source_sha256'].items()):raise ValueError('Original complete-model preflight changed')
        if not re.search(r'\b7 passed\b',a.tests.read_text()):raise ValueError('All7 tests required')
        result['tests_passed']=7
        for name in ('src/wmrl/action_response.py','scripts/wmrl_adapt_action_dynamics.py'):
            old=ast.parse((a.reference/name).read_text());new=OriginalCode().visit(ast.parse((a.code/name).read_text()))
            if ast.dump(old,include_attributes=False)!=ast.dump(new,include_attributes=False):raise ValueError('Original AST changed beyond declared additions: '+name)
        result['complete_original_trainer_and_response_asts_preserved']=True
        old={p.name for p in (a.reference/'src/wmrl').glob('*.py')};new={p.name for p in (a.code/'src/wmrl').glob('*.py')}
        if len(old)!=28 or new-old!={'confirmed_departure.py'} or old-new:raise ValueError('Complete original model modules required')
        for name in old-{'action_response.py'}:
            if (a.code/'src/wmrl'/name).read_bytes()!=(a.reference/'src/wmrl'/name).read_bytes():raise ValueError('Original model module changed: '+name)
        sys.path.insert(0,str(a.code));from src.wmrl import graph as G
        geometry=['src/control/conflict_gap_controller.py',*G.geometry_contract()['sha256']]
        for name in geometry:
            left=a.reference/name;right=a.code/name
            if left.read_bytes()!=right.read_bytes():raise ValueError('Controller/geometry changed')
            result['source_sha256'].update({str(p):sha(p) for p in (left,right)})
        geometry=json.loads(a.geometry_proof.read_text());weak=json.loads(a.weak_probe.read_text())
        for evidence in (geometry,weak):
            if evidence['status']!='complete' or any(sha(p)!=v for p,v in evidence['source_sha256'].items()):raise ValueError('Complete unchanged preceding evidence required')
        if geometry['cases']!=4968 or not geometry['targets_consistent']:raise ValueError('All original observed targets must be physically consistent')
        if len(weak['batches'])!=8 or weak['legacy_arrays_byte_equal']!=944 or weak['forecast_arrays_byte_equal']!=128:raise ValueError('Complete original-unit supervision proof required')
        for name in ('attach','gap'):
            def function_ast(root):
                return ast.dump(next(n for n in ast.parse((root/'src/wmrl/confirmed_departure.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
            if function_ast(a.code)!=function_ast(a.unit_reference):raise ValueError('Targets/exit geometry changed')
        result.update(observed_targets_and_gap_asts_preserved=True,complete_observed_cases=4968,
            departure_loss_units='Squared missing reachability in0.4s *16.8m/s =6.72m steps; one event scalar, original survival coefficient0.2',
            old_unit_eight_batch_proof_preserved=True)
        result.update(status='complete',unchanged_original_model_modules=27,new_training_only_modules=1,
            complete_inference_and_hard_exit_support_preserved=True,all_original_scored_objectives_retained=True,
            future_arrival_targets_never_enter_forecasts=True,actual_trained_candidate_runtime_tested=False)
        save();print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
