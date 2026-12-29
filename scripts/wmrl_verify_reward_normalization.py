#!/usr/bin/env python3
"""Verify isolated optional normalization of all four factual event losses."""
from pathlib import Path
import argparse,ast,hashlib,json,sys


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class StripOptional(ast.NodeTransformer):
    def __init__(self,trainer):self.trainer=trainer;self.removed=0
    def visit_If(self,node):
        key='factual_reward_denominator_audit' if self.trainer else 'event_reward_denominators'
        if key in ast.unparse(node.test):
            self.removed+=1;return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if self.trainer and isinstance(node.value,ast.Call) and any(
            isinstance(a,ast.Constant) and a.value=='--factual-reward-denominator-audit' for a in node.value.args):
            self.removed+=1;return None
        return self.generic_visit(node)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference-code','protocol','audit','tests','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    result=dict(status='checking',source_sha256={},model_updated=False,actor_trained=False,joint_qualified=False)
    def remember(p):result['source_sha256'][str(p)]=sha(p)
    def save():
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(a.output)
    for p in (Path(__file__).resolve(),a.protocol,a.audit,a.tests):remember(p)
    save()
    try:
        if '4 passed' not in a.tests.read_text():raise ValueError('All four normalization tests required')
        result['tests_passed']=4;result['default_off_ast']={}
        for name,trainer,expected in [('src/wmrl/rssm_training.py',False,1),('scripts/wmrl_adapt_action_dynamics.py',True,4)]:
            old=a.reference_code/name;new=a.code/name
            remember(old);remember(new)
            original=ast.parse(old.read_text());actual=ast.parse(new.read_text());strip=StripOptional(trainer);actual=strip.visit(actual)
            if strip.removed!=expected or ast.dump(original,include_attributes=False)!=ast.dump(actual,include_attributes=False):
                raise ValueError('Original complete AST changed: '+name)
            result['default_off_ast'][name]=dict(equal=True,optional_nodes_removed=strip.removed)
        before={p.name:p for p in (a.reference_code/'src/wmrl').glob('*.py')}
        after={p.name:p for p in (a.code/'src/wmrl').glob('*.py')}
        if set(after)-set(before)!={'reward_normalization.py'} or set(before)-set(after):
            raise ValueError('Unexpected module schema change')
        unchanged=[]
        for name,p in before.items():
            remember(p);remember(after[name])
            if name!='rssm_training.py':
                if sha(p)!=sha(after[name]):raise ValueError('Original module changed: '+name)
                unchanged.append(name)
        for name in ('src/control/conflict_gap_controller.py','data/metadata/movement_map.json',
                     'data/metadata/junction_82_conflict_zones.json','data/sumo/chongqing_full.net.xml'):
            old=a.reference_code/name;new=a.code/name;remember(old);remember(new)
            if sha(old)!=sha(new):raise ValueError('Control/geometry changed')
        for name in ('src/wmrl/reward_normalization.py','tests/test_wmrl_reward_normalization.py'):
            remember(a.code/name)
        sys.path.insert(0,str(a.code))
        from src.wmrl import reward_normalization as N
        protocol=json.loads(a.protocol.read_text());denominators,proof=N.load(a.audit,protocol)
        for p,h in result['source_sha256'].items():
            if sha(p)!=h:raise ValueError('Preflight input changed')
        result.update(status='complete',unchanged_original_model_modules=unchanged,
            all_inference_and_controller_bytes_unchanged=True,all_original_losses_and_sampler_ast_preserved=True,
            conditional_reward_mean_per_window={k:v.tolist() for k,v in denominators.items()},
            full_training_population_proof=proof,trained_candidate_runtime_tested=False)
        save();print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','unchanged_original_model_modules')}))
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
