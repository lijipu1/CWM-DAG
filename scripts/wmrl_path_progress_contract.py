"""Enforce the single architecture/input change against the full joint trainer."""
import ast


def verify_training_change(before,after):
    tree=ast.parse(after)
    expected_read=ast.parse('''
def read_window(path,path_progress=False):
    with np.load(path) as z:result={k:z[k] for k in z.files}
    if path_progress:
        from src.wmrl.path_progress_data import supplement
        result.update(supplement(path,result))
    return result
''').body[0]
    def dump(node):return ast.dump(node,include_attributes=False)
    def enabled(node):
        return (isinstance(node,ast.Call) and dump(node)==dump(ast.parse("M.uses_path_progress(parent['params'])",mode='eval').body))
    original=ast.parse(before)
    original_read=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='read_window')
    class Strip(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.module=='src.wmrl':node.names=[n for n in node.names if (n.name,n.asname)!=('rssm','M')]
            return node
        def visit_FunctionDef(self,node):
            if node.name=='read_window':
                expected_read.decorator_list=node.decorator_list
                if dump(node)!=dump(expected_read):raise ValueError('Unexpected replay recovery implementation')
                return original_read
            if node.name=='sample_windows':
                if node.args.args[-1].arg!='path_progress' or dump(node.args.defaults[-1])!=dump(ast.Constant(False)):
                    raise ValueError('Unexpected progress window flag')
                node.args.args.pop();node.args.defaults.pop()
            return self.generic_visit(node)
        def visit_If(self,node):
            if enabled(node.test):
                expected=ast.parse('''
if M.uses_path_progress(parent['params']):
    protocol['path_progress_schema']='signed_observed_prefix_two_substeps_v1'
    protocol['path_progress_inputs']='complete observed prefix at fitting origins; predicted frames only during every rollout; explicit unknown origins and stop-gradient births; no graph topology/objective/gate change'
''').body[0]
                if dump(node)!=dump(expected):raise ValueError('Unexpected progress protocol fields')
                return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            for kw in node.keywords:
                if kw.arg=='path_progress' and not enabled(kw.value):raise ValueError('Unexpected path memory switch')
            node.keywords=[k for k in node.keywords if k.arg!='path_progress']
            if isinstance(node.func,ast.Name) and node.func.id=='read_window' and len(node.args)==2:
                if not isinstance(node.args[1],ast.Name) or node.args[1].id!='path_progress':raise ValueError('Unexpected cache memory switch')
                node.args.pop()
            if isinstance(node.func,ast.Name) and node.func.id=='sample_windows' and len(node.args)==4:
                if not enabled(node.args[3]):raise ValueError('Unexpected replay memory switch')
                node.args.pop()
            return self.generic_visit(node)
    if dump(Strip().visit(tree))!=dump(original):raise ValueError('Original full trainer changed beyond path-memory plumbing')


def verify_protocols(before,after):
    extra={'path_progress_schema','path_progress_inputs'}
    changed={k for k in set(before)|set(after) if before.get(k)!=after.get(k)}
    if changed!={'parent_sha256','code_sha256',*extra}:
        raise ValueError('An objective, data source, budget or selector changed')
    if after['path_progress_schema']!='signed_observed_prefix_two_substeps_v1':raise ValueError('Unexpected path memory schema')
