"""Reject accidental changes outside explicit joint HDV training plumbing."""
import ast


def verify_training_change(before,after):
    def enabled(node):
        return isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='a' and node.attr=='joint_hdv_graph'
    class Strip(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if node.name=='mask_joint_hdv_graph_gradients':return None
            return self.generic_visit(node)
        def visit_If(self,node):
            if any(enabled(n) for n in ast.walk(node.test)):return None
            return self.generic_visit(node)
        def visit_IfExp(self,node):
            if enabled(node.test):return self.visit(node.orelse)
            return self.generic_visit(node)
        def visit_Expr(self,node):
            call=node.value
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='add_argument':
                if call.args and isinstance(call.args[0],ast.Constant) and call.args[0].value=='--joint-hdv-graph':return None
            return self.generic_visit(node)
    def normalized(source,strip):
        tree=ast.parse(source)
        if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str):tree.body.pop(0)
        if strip:tree=Strip().visit(tree)
        return ast.dump(tree,include_attributes=False)
    if normalized(before,False)!=normalized(after,True):
        raise ValueError('Original full training code changed outside the joint HDV option')


def verify_protocols(before,after):
    changes={k for k in set(before)|set(after) if before.get(k)!=after.get(k)}
    if changes!={'code_sha256','joint_hdv_graph','frozen'} or after['joint_hdv_graph'] is not True:
        raise ValueError('Joint HDV control changed another experiment field')
    source_changes={k for k in set(before['code_sha256'])|set(after['code_sha256'])
                    if before['code_sha256'].get(k)!=after['code_sha256'].get(k)}
    if source_changes!={'scripts/wmrl_adapt_action_dynamics.py'}:
        raise ValueError('Joint HDV control changed another numerical module')
