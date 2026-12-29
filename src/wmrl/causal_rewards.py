"""Observable-history event decoder, added to the complete v4 graph RSSM.

Independent calibrated members preserve uncertainty in sparse terminal costs.
The original graph/action event module feeds a trainable residual adapter. Its
zero initialization preserves the audited readout exactly during migration.
"""
import numpy as np
from src.wmrl import causal_features as C

POLICY_KIND='entity_graph_causal_rssm_v5'
RICH_POLICY_KIND='entity_graph_network_history_rssm_v6'
SIGNED_POLICY_KIND='entity_graph_signed_history_rssm_v7'
LANE_POLICY_KIND='entity_graph_physical_lane_rssm_v8'
KINEMATIC_POLICY_KIND='entity_graph_kinematic_rssm_v9'
CUMULATIVE_POLICY_KIND='entity_graph_bounded_motion_rssm_v10'
CLOCK_POLICY_KIND='entity_graph_recorded_clock_rssm_v11'
OBSTACLE_POLICY_KIND='entity_graph_noncooperative_obstacle_rssm_v12'
PROGRESS_POLICY_KIND='entity_graph_signed_path_progress_rssm_v13'
EXIT_SUPPORT_POLICY_KIND='entity_graph_causal_exit_support_rssm_v14'
KINDS=(POLICY_KIND,RICH_POLICY_KIND,SIGNED_POLICY_KIND,LANE_POLICY_KIND,KINEMATIC_POLICY_KIND,CUMULATIVE_POLICY_KIND,CLOCK_POLICY_KIND,OBSTACLE_POLICY_KIND,PROGRESS_POLICY_KIND,EXIT_SUPPORT_POLICY_KIND)


def history_mode(params):
    return {193:True,277:'rich',349:'signed'}[params['causal_mean'].shape[-1]]


def kind(params):
    from src.wmrl import rssm as M
    if M.uses_lane_geometry(params):
        if history_mode(params)!='signed':raise ValueError('Physical-lane v8 requires complete signed history')
        if M.uses_noncooperative_obstacles(params):
            if not M.uses_recorded_clock(params):raise ValueError('Noncooperative v12 requires the complete v11 physical model')
            if M.uses_exit_support(params):return EXIT_SUPPORT_POLICY_KIND
            if M.uses_path_progress(params):return PROGRESS_POLICY_KIND
            return OBSTACLE_POLICY_KIND
        if M.uses_recorded_clock(params):return CLOCK_POLICY_KIND
        if M.uses_cumulative_motion(params):return CUMULATIVE_POLICY_KIND
        return KINEMATIC_POLICY_KIND if M.uses_kinematic_coupling(params) else LANE_POLICY_KIND
    return {True:POLICY_KIND,'rich':RICH_POLICY_KIND,'signed':SIGNED_POLICY_KIND}[history_mode(params)]


def upgrade(params,readouts):
    from src.wmrl import rssm as M
    expected=M.init(0)
    M.validate_lane_geometry(params)
    if M.uses_lane_geometry(params):expected=M.with_lane_geometry(expected)
    if M.uses_kinematic_coupling(params):expected=M.with_kinematic_coupling(expected)
    if M.uses_cumulative_motion(params):expected=M.with_cumulative_motion(expected)
    if M.uses_recorded_clock(params):expected=M.with_recorded_clock(expected)
    if M.uses_noncooperative_obstacles(params):
        if not M.uses_recorded_clock(params):raise ValueError('Noncooperative v12 requires the complete v11 physical model')
        expected=M.with_noncooperative_obstacles(expected)
    if M.uses_path_progress(params):expected=M.with_path_progress(expected)
    if M.uses_exit_support(params):expected=M.with_exit_support(expected)
    if set(params)!=set(expected) or any(params[k].shape!=v.shape for k,v in expected.items()):
        raise ValueError('Causal migration requires the complete v4 schema')
    if not readouts:raise ValueError('At least one fitted causal readout is required')
    features=readouts[0]['mean'].shape[-1]
    if features not in (193,277,349):raise ValueError('Unsupported causal feature contract')
    if M.uses_lane_geometry(params) and features!=349:raise ValueError('Physical-lane v8 requires complete signed history')
    shapes={'cost_w0':(features,128),'cost_b0':(128,),'cost_w1':(128,64),'cost_b1':(64,),
            'cost_w2':(64,4),'cost_b2':(4,),'exit_w0':(features,64),'exit_b0':(64,),
            'exit_w1':(64,1),'exit_b1':(1,),'mean':(features,),'scale':(features,)}
    for row in readouts:
        if set(row)!=set(shapes) or any(row[k].shape!=shape for k,shape in shapes.items()):
            raise ValueError('Causal readout feature/network contract mismatch')
        if not all(np.isfinite(v).all() for v in row.values()) or np.any(row['scale']<=0):
            raise ValueError('Invalid readout parameters')
    p={k:np.array(v,copy=True) for k,v in params.items()}
    for name in shapes:p['causal_'+name]=np.stack([r[name] for r in readouts]).astype(np.float32)
    # Every original graph feature and the original event hidden layer remain.
    graph_dim=3*(M.H+M.Z)+M.F+M.ACTION_DIM+M.COND_DIM+96
    p['causal_graph_w']=np.zeros((graph_dim,5),np.float32)
    p['causal_graph_b']=np.zeros(5,np.float32)
    return p


def validate(params):
    from src.wmrl import rssm as M
    k=params['causal_mean'].shape[0]
    readouts=[{name.removeprefix('causal_'):v[i] for name,v in params.items()
              if name.startswith('causal_') and name not in ('causal_graph_w','causal_graph_b')} for i in range(k)]
    base={name:params[name] for name in M.init(0)}
    if M.uses_lane_geometry(params):base[M.LANE_GEOMETRY_KEY]=params[M.LANE_GEOMETRY_KEY]
    if M.uses_kinematic_coupling(params):base[M.KINEMATIC_KEY]=params[M.KINEMATIC_KEY]
    if M.uses_cumulative_motion(params):base[M.CUMULATIVE_MOTION_KEY]=params[M.CUMULATIVE_MOTION_KEY]
    if M.uses_recorded_clock(params):base[M.RECORDED_CLOCK_KEY]=params[M.RECORDED_CLOCK_KEY]
    if M.uses_noncooperative_obstacles(params):base[M.NONCOOPERATIVE_KEY]=params[M.NONCOOPERATIVE_KEY]
    if M.uses_path_progress(params):
        base[M.PATH_PROGRESS_KEY]=params[M.PATH_PROGRESS_KEY]
        for name in M.PATH_PROGRESS_LAYERS:base['progress_'+name+'_w']=params['progress_'+name+'_w']
    if M.uses_exit_support(params):base[M.EXIT_SUPPORT_KEY]=params[M.EXIT_SUPPORT_KEY]
    expected=upgrade(base,readouts)
    if set(params)!=set(expected) or any(params[name].shape!=v.shape for name,v in expected.items()):
        raise ValueError('Causal v5 parameter schema mismatch')


def components(p,raw,mask,ctrl,history,graph_input,xp):
    if history is None:raise ValueError('Causal v5 needs the full observable prefix ledger')
    if history.shape!=raw.shape[:-1]+(p['causal_mean'].shape[-1]-C.CURRENT_DIM,):raise ValueError('Causal history shape mismatch')
    context=C.movement_context(raw,mask,ctrl,xp)
    context=xp.broadcast_to(context[...,None,:],raw.shape[:-1]+(60,))
    features=xp.concatenate([raw,context,history],-1)
    return from_features(p,features,mask,graph_input,xp)


def from_features(p,features,mask,graph_input,xp):
    raw=features[...,:30]
    mean=p['causal_mean'];scale=p['causal_scale']
    if xp is not np:
        from jax.lax import stop_gradient
        mean=stop_gradient(mean);scale=stop_gradient(scale)
    x=xp.clip((features[...,None,:]-mean)/scale,-20,20)
    relu=lambda v:xp.maximum(v,0)+.01*xp.minimum(v,0)
    sigmoid=lambda v:.5*(xp.tanh(v*.5)+1)
    # Saved layer names use w0/b0 rather than 0_w/0_b.
    layer=lambda v,name,i:xp.einsum('...kf,kfh->...kh',v,p[f'causal_{name}_w{i}'])+p[f'causal_{name}_b{i}']
    z=layer(relu(layer(relu(layer(x,'cost',0)),'cost',1)),'cost',2)
    hazard=layer(relu(layer(x,'exit',0)),'exit',1)[...,0]
    correction=graph_input @ p['causal_graph_w']+p['causal_graph_b']
    z=z+correction[...,None,:4];hazard=hazard+correction[...,4,None]
    departure=sigmoid(hazard)
    positive=xp.maximum(z[...,3],0)+xp.log1p(xp.exp(-xp.abs(z[...,3])))
    prob=sigmoid(z[...,2]);tail=sigmoid(z[...,1])
    icv=xp.clip(raw[...,12]+raw[...,13],0,1);hdv=xp.clip(raw[...,14],0,1)
    amplitude=xp.stack([z[...,0]*icv[...,None],tail*icv[...,None],
                        prob*positive*hdv[...,None]],-1)*mask[...,None,None]
    reward=(departure[...,None]*amplitude).mean(-2)
    event=departure.mean(-1)
    # Mixture conditional moments preserve E[event*cost], not E[event]*E[cost].
    weighted=lambda v:(departure*v).sum(-1)/xp.maximum(departure.sum(-1),1e-7)
    cond_prob=weighted(prob);cond_tail=weighted(tail)
    cond_amount=(departure*prob*positive).sum(-1)/xp.maximum((departure*prob).sum(-1),1e-7)
    logit=lambda v:xp.log(xp.maximum(v,1e-7))-xp.log(xp.maximum(1-v,1e-7))
    logits=xp.stack([weighted(z[...,0]),logit(cond_tail),logit(cond_prob),cond_amount],-1)
    conditional=reward/xp.maximum(event[...,None],1e-7)
    return reward,-logit(event),conditional,logits,cond_amount
