"""Offline, identity-free operator synthesis; no network calls in control ticks.

The language model supplies three bounded expressions, never executable Python.
Only physical features can cross the offline/online boundary. Native trajectories,
identities, seeds, free text and outcome labels are not operator inputs.
"""
from __future__ import annotations
import ast
import csv
import json
import math
from pathlib import Path
import random

FEATURES = frozenset(('distance', 'speed', 'icv_followers', 'hdv_followers',
                      'regret_slack', 'ncf_slack', 'speed_drop', 'arrival_shift', 'starvation_s'))
FUNCTIONS = ('vehicle_interference_weight', 'pair_split_preference', 'cooperative_priority_bonus', 'net_benefit_threshold_s')
DEFAULT = {
    FUNCTIONS[0]: '1 + 0.25 * features["icv_followers"] + 1.5 * features["hdv_followers"] + 1 / (0.1 + max(0, features["regret_slack"]))',
    FUNCTIONS[1]: '0.5',
    FUNCTIONS[2]: '0',
    FUNCTIONS[3]: '0.25',
}
LIMITS = {FUNCTIONS[0]: (0.1, 20.), FUNCTIONS[1]: (0., 1.), FUNCTIONS[2]: (-1., 1.), FUNCTIONS[3]: (0.1, 1.5)}
HELPERS = {'clip': (3, 3), 'min': (2, 4), 'max': (2, 4), 'abs': (1, 1),
           'exp': (1, 1), 'tanh': (1, 1), 'sqrt': (1, 1)}


def _bounded(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError('Nonfinite symbolic input/output')
    return max(-1e6, min(1e6, x))


def _validate(expression, name):
    if not isinstance(expression, str) or len(expression) > 2048:
        raise ValueError('Expression too long')
    try:
        tree = ast.parse(expression, mode='eval')
    except (SyntaxError, RecursionError) as exc:
        raise ValueError('Invalid expression') from exc
    if len(list(ast.walk(tree))) > 100:
        raise ValueError('Expression exceeds 100 AST nodes')
    dicts = {'features'} if name == FUNCTIONS[0] else {'u_feat', 'v_feat'}
    def check(node, depth=0):
        if depth > 16: raise ValueError('Expression too deep')
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 1e4: raise ValueError('Constant out of range')
        elif isinstance(node, ast.Subscript):
            if not (isinstance(node.value, ast.Name) and node.value.id in dicts
                    and isinstance(node.slice, ast.Constant) and node.slice.value in FEATURES):
                raise ValueError('Only physical feature subscripts are allowed')
        elif isinstance(node, ast.Name) and node.id == 'gap_deficit_s' and name != FUNCTIONS[0]: pass
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            check(node.left, depth+1); check(node.right, depth+1)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            check(node.operand, depth+1)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in HELPERS:
            lo, hi = HELPERS[node.func.id]
            if node.keywords or not lo <= len(node.args) <= hi: raise ValueError('Invalid helper arguments')
            for a in node.args: check(a, depth+1)
        else: raise ValueError('Forbidden symbolic syntax')
    check(tree.body)
    return tree.body


def _interpret(node, env):
    if isinstance(node, ast.Constant): return float(node.value)
    if isinstance(node, ast.Name): return env[node.id]
    if isinstance(node, ast.Subscript): return env[node.value.id][node.slice.value]
    if isinstance(node, ast.UnaryOp):
        x = _interpret(node.operand, env)
        return x if isinstance(node.op, ast.UAdd) else -x
    if isinstance(node, ast.BinOp):
        a,b = _interpret(node.left, env), _interpret(node.right, env)
        if isinstance(node.op, ast.Add): value = a+b
        elif isinstance(node.op, ast.Sub): value = a-b
        elif isinstance(node.op, ast.Mult): value = a*b
        else:
            if abs(b) < 1e-9: raise ValueError('Symbolic division by zero')
            value = a/b
        return _bounded(value)
    args = [_interpret(a, env) for a in node.args]; name = node.func.id
    if name == 'clip': return max(min(args[1:]), min(max(args[1:]), args[0]))
    if name == 'min': return min(args)
    if name == 'max': return max(args)
    x=args[0]
    if name == 'abs': return abs(x)
    if name == 'exp': return math.exp(max(-13., min(13., x)))
    if name == 'tanh': return math.tanh(x)
    if x < 0: raise ValueError('Negative square root')
    return math.sqrt(x)


class DynamicRowOperator:
    def __init__(self, expressions=None, *, bounds=None):
        self.bounds = dict(LIMITS if bounds is None else bounds)
        if set(self.bounds) != set(FUNCTIONS) or any(len(v)!=2 or not all(math.isfinite(x) for x in v) or v[0]>v[1] for v in self.bounds.values()):
            raise ValueError("Invalid operator bounds")
        self.expressions = dict(DEFAULT if expressions is None else expressions)
        self.expressions.setdefault(FUNCTIONS[3], '0.25')
        if set(self.expressions) != set(FUNCTIONS): raise ValueError('Three expressions and optional threshold required')
        self.trees = {name: _validate(self.expressions[name], name) for name in FUNCTIONS}

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        return cls(payload['expressions'], bounds=payload.get('bounds'))

    def _call(self, name, **env):
        clean = {k: {f: _bounded(v.get(f, 0.)) for f in FEATURES} if isinstance(v, dict)
                 else _bounded(v) for k,v in env.items()}
        lo,hi=self.bounds[name]
        return max(lo, min(hi, _bounded(_interpret(self.trees[name], clean))))

    def vehicle_interference_weight(self, features):
        return self._call(FUNCTIONS[0], features=features)

    def pair_split_preference(self, u_feat, v_feat, gap_deficit_s):
        return self._call(FUNCTIONS[1], u_feat=u_feat, v_feat=v_feat, gap_deficit_s=gap_deficit_s)

    def cooperative_priority_bonus(self, u_feat, v_feat, gap_deficit_s):
        return self._call(FUNCTIONS[2], u_feat=u_feat, v_feat=v_feat, gap_deficit_s=gap_deficit_s)

    def net_benefit_threshold_s(self, u_feat, v_feat, gap_deficit_s=0.):
        return self._call(FUNCTIONS[3], u_feat=u_feat, v_feat=v_feat, gap_deficit_s=gap_deficit_s)


def random_operators(budget, seed=0):
    """Same number of synthesized candidates as the LLM; no outcome selection."""
    if not 1 <= budget <= 64: raise ValueError('Invalid synthesis budget')
    rng=random.Random(seed)
    return [DynamicRowOperator({FUNCTIONS[0]:
        f'{rng.uniform(.5,2):.6f} + {rng.uniform(.1,.8):.6f} * features["icv_followers"] + {rng.uniform(1,3):.6f} * features["hdv_followers"]',
        FUNCTIONS[1]: f'{rng.uniform(.2,.8):.6f}', FUNCTIONS[2]: f'{rng.uniform(-.2,.2):.6f}', FUNCTIONS[3]: f'{rng.uniform(.1,1.5):.6f}'}) for _ in range(budget)]


def conflict_cards(runtime_dir, paired_csv=None):
    """Completed-run attribution. Join IDs locally and emit a strict whitelist.

    Paired outcomes are offline diagnostics only, never symbolic feature names.
    Missing physical measurements stay null rather than fabricated zeros.
    """
    directory=Path(runtime_dir)
    summary_path=directory/'episode_summary.json'
    if not summary_path.exists(): summary_path=directory.parent/'episode_summary.json'
    summary=json.loads(summary_path.read_text())
    if not summary.get('all_arrived') or summary.get('pending_depart_count', 0):
        raise ValueError('Attribution requires a completed run, including all vehicles')
    audit=json.loads((directory/'conflict_gap_audit.json').read_text())
    outcomes={}
    if paired_csv:
        with Path(paired_csv).open() as f:
            for row in csv.DictReader(f):
                outcomes[row.get('vehicle_id')] = {k: float(row[k]) for k in (
                    'waiting_time_delta', 'time_loss_delta') if row.get(k)}
    cards=[]; frames={}
    with (directory/'plan_log.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            # The source can contain IDs, seed labels and free text. None is copied.
            movement=row.get('movement_id','')
            movement=movement if movement in {d+'_'+t for d in ('N','S','E','W') for t in ('L','R','S')} else 'unspecified'
            speed=row.get('speed')
            card={'movement':movement, 'distance':row.get('distance_to_stop_line'),
                  'speed':speed, 'gap_deficit_s': max(0., row.get('planned_entry_time',0)-row.get('free_flow_entry_time',0)),
                  'shadow_regret_slack':audit.get('config',{}).get('courtesy_max_delay_s',1.)-row.get('order_regret_s',0),
                  'icv_followers':row.get('reciprocal_icv_followers'), 'hdv_followers':row.get('reciprocal_hdv_followers'),
                  'observed_outcome': ('rolling' if speed>3 else 'stop' if speed<.1 else 'slow') if row.get('inside_conflict_zone') and isinstance(speed,(int,float)) else 'upstream',
                  'rejection': 'certificate' if not row.get('certificate') else 'none',
                  'paired_outcome':outcomes.get(row.get('vehicle_id'),{})}
            # Reject unexpected strings / NaNs in numeric fields before any LLM call.
            for k in ('distance','speed','gap_deficit_s','shadow_regret_slack','icv_followers','hdv_followers'):
                if card[k] is not None: card[k]=_bounded(card[k])
            stamp=row.get('simulation_time', 0.)
            binding=row.get('binding_vehicle_ids', [])
            if isinstance(binding,str):
                try: binding=json.loads(binding)
                except json.JSONDecodeError: binding=[]
            if not isinstance(binding,list): binding=[]
            frames.setdefault(stamp,[]).append((row.get('vehicle_id'),binding,card))
    # Join runtime dependency edges while IDs are local, then discard them.
    # Missing peer observations are explicit, not invented physical features.
    for rows in frames.values():
        by_id={identity:(binding,card) for identity,binding,card in rows}
        remaining=set(by_id)
        while remaining:
            first=next(identity for identity,_,_ in rows if identity in remaining)
            component={first}; changed=True
            while changed:
                expanded=component|{identity for identity,(binding,_) in by_id.items()
                                    if identity in component or component.intersection(binding)}
                expanded|={peer for identity in component for peer in by_id[identity][0] if peer in by_id}
                changed=expanded!=component; component=expanded
            remaining-=component
            members=[by_id[identity][1] for identity in component]
            members.sort(key=lambda c:json.dumps(c,sort_keys=True))
            cards.append({'cluster_size':len(members),'members':members,
                          'missing_peer_count':sum(peer not in by_id for identity in component for peer in by_id[identity][0])})
    # Aggregate anonymous equivalent physical cards; do not preserve ID or time order.
    counts={}
    for card in cards:
        key=json.dumps(card,sort_keys=True,allow_nan=False); counts[key]=counts.get(key,0)+1
    return [dict(json.loads(k), count=counts[k]) for k in sorted(counts)]



def _validate_cards(cards):
    """Enforce the same data boundary even for callers other than the extractor."""
    keys={'cluster_size','members','missing_peer_count','count','movement','distance','speed',
          'gap_deficit_s','shadow_regret_slack','icv_followers','hdv_followers','observed_outcome',
          'rejection','paired_outcome','waiting_time_delta','time_loss_delta'}
    strings={'unspecified','rolling','stop','slow','upstream','certificate','none'}|{
        d+'_'+t for d in ('N','S','E','W') for t in ('L','R','S')}
    def visit(x,depth=0):
        if depth>8: raise ValueError('Attribution too deep')
        if isinstance(x,dict):
            if not set(x)<=keys: raise ValueError('Identity or unsupported attribution field')
            for v in x.values(): visit(v,depth+1)
        elif isinstance(x,list):
            if len(x)>100000: raise ValueError('Attribution too large')
            for v in x: visit(v,depth+1)
        elif isinstance(x,str):
            if x not in strings: raise ValueError('Free text forbidden in attribution')
        elif x is not None: _bounded(x)
    visit(cards)

AUDIT_KEYS = frozenset(('rejected_regret', 'rejected_hdv_intrusion', 'rejected_rolling_speed',
                        'rejected_swept_pet', 'accepted'))


def synthesize(cards, *, endpoint=None, model='gpt-6-astra', seed=0, backend='http', audit_summary=None, artifact_dir=None):
    """Offline synthesis. The CLI sees only anonymous cards in an isolated mount namespace."""
    _validate_cards(cards)
    audit_summary = dict(audit_summary or {})
    if not set(audit_summary) <= AUDIT_KEYS or any(type(v) is not int or v < 0 for v in audit_summary.values()):
        raise ValueError('Invalid anonymous audit summary')
    prompt = (
        'Synthesize ONE counterfactual operator for conflict-point DAG reciprocal rolling pass-by. '
        'Return JSON with exactly an expressions object containing three expression strings: '
        + ', '.join(FUNCTIONS) + '. No tools, files or external data are needed or allowed. '
        'Use only features["name"] for vehicle_interference_weight; u_feat["name"], v_feat["name"] '
        'and gap_deficit_s for pair functions. Allowed physical feature names: ' + ', '.join(sorted(FEATURES)) + '. '
        'distance is remaining distance to the planning hold in meters; speed is m/s; followers are same-lane counts; '
        'regret_slack is remaining allowed delay relative to the statutory shadow; ncf_slack is time to the '
        'noncooperative deadline; speed_drop is entry-speed loss vs shadow; arrival_shift is delay vs free flow. '
        'starvation_s is max(0, statutory shadow entry time minus shadow free-flow entry time). '
        'The weight, clipped to [0.1,20], multiplies arrival_shift squared plus 0.1 times speed_drop squared. '
        'For leader u before follower v, gap_deficit_s is conservative whole-vehicle conflict-zone clearance '
        'plus PET minus unshifted follower arrival, maximized over shared conflict points. '
        'The analytical split minimizes w_u*rush^2+w_v*yield^2 under reachable rush/yield limits. '
        'pair_split_preference is clipped [0,1]: 0.5 keeps the analytical rush, 0 suppresses it, 1 doubles it '
        'before physical clipping. cooperative_priority_bonus is clipped [-1,1] and subtracted from cost. '
        'All certificates, all-vehicle regret, swept PET and HDV intrusion vetoes remain mandatory. '
        'Weight HDV follower interference more than ICV followers. Diagnose physical bottlenecks from the '
        'training-only anonymous rejection totals and cards. Propose conservative smooth expressions. '
        'Only + - * / and clip/min/max/abs/exp/tanh/sqrt; no comparisons, statements, attributes or IO. '
        'CRITICAL: each expression must contain <= 100 AST nodes (including context/operator nodes). '
        'Aim for at most 200 characters and 30 AST nodes per expression to stay safely below this limit. '
        'Use short simple formulas, not large expansions. There is a hard AST complexity validator. '
        'Outcomes are offline diagnosis only and cannot be runtime expression inputs. '
        'Rejection totals: ' + json.dumps(audit_summary, sort_keys=True) +
        '. Anonymous physical cards: ' + json.dumps(cards[:64], allow_nan=False))
    if backend == 'codex_cli':
        answer, usage = _codex_synthesize(prompt, model)
    elif backend == 'http':
        from src.control.llm_client import chat_json
        answer = chat_json(endpoint=endpoint,model=model,prompt=prompt,timeout_s=60,seed=seed,max_tokens=1000)
        usage = {k:answer.get(k) for k in ('model_latency_s','completion_tokens')}
    else:
        raise ValueError('Unknown synthesis backend')
    if artifact_dir is not None:
        directory=Path(artifact_dir);directory.mkdir(parents=True,exist_ok=True)
        (directory/'raw_answer.json').write_text(json.dumps(answer,indent=2))
        (directory/'usage.json').write_text(json.dumps(usage,indent=2))
        (directory/'prompt.txt').write_text(prompt)
    operator = DynamicRowOperator(answer['expressions'])
    if any(len(list(ast.walk(ast.parse(expr, mode='eval')))) > 100 for expr in operator.expressions.values()):
        raise ValueError('Synthesis expression exceeds 100 AST nodes')
    usage.update(cli_attempts=1 if backend == 'codex_cli' else 0, valid_responses=1)
    return operator, usage


def _codex_synthesize(prompt, model, schema_override=None):
    import hashlib
    import os
    import shutil
    import subprocess
    import tempfile
    import time
    root = Path(__file__).resolve().parents[2]
    runtime = root / '.runtime_tmp'
    runtime.mkdir(exist_ok=True)
    schema = {'type':'object','additionalProperties':False,'required':['expressions'],
              'properties':{'expressions':{'type':'object','additionalProperties':False,
                'required':list(FUNCTIONS),'properties':{k:{'type':'string'} for k in FUNCTIONS}}}}
    if schema_override is not None: schema = schema_override
    # Read-only Codex alone restricts writes, not reads. A minimal bwrap root
    # additionally hides /home, /media and /data from the entire child process.
    with tempfile.TemporaryDirectory(dir=runtime, prefix='synthesis_') as directory:
        work = Path(directory)
        (work/'schema.json').write_text(json.dumps(schema))
        (work/'.codex').mkdir(mode=0o700)
        auth = Path(os.environ.get('CODEX_HOME', str(Path.home()/'.codex'))) / 'auth.json'
        shutil.copyfile(auth, work/'.codex/auth.json')
        (work/'.codex/auth.json').chmod(0o600)
        command = ['bwrap', '--die-with-parent', '--unshare-all', '--share-net']
        for path in ('/usr','/bin','/lib','/lib64','/etc'):
            if Path(path).exists(): command += ['--ro-bind',path,path]
        command += ['--proc','/proc','--dev','/dev','--bind',str(work),'/tmp',
                    '--chdir','/tmp','--clearenv','--setenv','PATH','/usr/bin:/bin',
                    '--setenv','HOME','/tmp',
                    '--setenv','TMPDIR','/tmp','--setenv','XDG_CACHE_HOME','/tmp/cache',
                    '--setenv','CUDA_VISIBLE_DEVICES','','--setenv','JAX_PLATFORMS','cpu',
                    '/usr/lib/chatgpt/resources/codex','exec','-m',model,'--ephemeral',
                    '--ignore-user-config','--ignore-rules','-s','read-only','--skip-git-repo-check',
                    '-C','/tmp','--output-schema','/tmp/schema.json','-o','/tmp/operator.json','-']
        # Preserve transport proxy settings only; no host secrets or project
        # environment are passed through the anonymous synthesis boundary.
        cli_index = command.index('/usr/lib/chatgpt/resources/codex')
        proxy_env = []
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'):
            if os.environ.get(key): proxy_env += ['--setenv', key, os.environ[key]]
        command[cli_index:cli_index] = proxy_env
        started = time.monotonic()
        proc = subprocess.run(command,input=prompt,text=True,capture_output=True,timeout=900)
        usage = dict(backend='codex_cli',model=model,model_latency_s=time.monotonic()-started,
                     prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                     isolation='bwrap minimal root; repository, home and data absent',returncode=proc.returncode,
                     stdout=proc.stdout,stderr=proc.stderr)
        if proc.returncode or not (work/'operator.json').is_file():
            raise RuntimeError('Codex synthesis failed: ' + proc.stderr[-4000:])
        return json.loads((work/'operator.json').read_text()), usage
