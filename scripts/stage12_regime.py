"""Exact tested-grid regime boundaries, with complete paired denominators."""
FLOWS=tuple(range(800,3001,200))
PENS=(.1,.2,.4,.6,.8,1.)
SEEDS=(42,73)
BASELINES=('NonCoop-Rule','Signal-Control','Max-Pressure')


def summarize(records):
    by_key={}
    for row in records:
        key=(*row['case'],row['method'])
        if key in by_key:
            raise ValueError(f'Duplicate scenario/method: {key}')
        by_key[key]=row
    missing=[(q,p,s,m) for q in FLOWS for p in PENS for s in SEEDS
             for m in (*BASELINES,'CWM-DAG') if (q,p,s,m) not in by_key]
    if missing:
        return dict(complete=False,missing=missing,Q_crit=None,p_W_star=None,p_joint_star=None)
    cells=[]
    for q in FLOWS:
        for p in PENS:
            paired=[by_key[q,p,s,m] for s in SEEDS for m in (*BASELINES,'CWM-DAG')]
            for s in SEEDS:
                rows=[by_key[q,p,s,m] for m in (*BASELINES,'CWM-DAG')]
                if len({r['generated_population'] for r in rows})!=1 or len({r['route_sha256'] for r in rows})!=1:
                    raise ValueError('Unpaired demand population or route bytes')
            complete=all(r['completed']==r['generated_population'] and not r.get('terminated_early',False) for r in paired)
            safe=all(by_key[q,p,s,'CWM-DAG']['icv_collisions']==0 for s in SEEDS)
            means={}
            for m in (*BASELINES,'CWM-DAG'):
                rows=[by_key[q,p,s,m] for s in SEEDS]
                n=sum(r['generated_population'] for r in rows)
                means[m]={k:sum(r['All'][k]*r['generated_population'] for r in rows)/n
                          for k in ('waiting_time','time_loss')}
            own=means['CWM-DAG']
            waiting=complete and safe and all(own['waiting_time']<=means[m]['waiting_time'] for m in BASELINES)
            joint=waiting and all(own['time_loss']<=means[m]['time_loss'] for m in BASELINES)
            cells.append(dict(flow=q,penetration=p,completed=complete,icv_collision_free=safe,
                              means=means,waiting_dominance=waiting,joint_dominance=joint,
                              signal_waiting_gain=min(means[m]['waiting_time'] for m in ('Signal-Control','Max-Pressure'))-own['waiting_time']))
    table={(r['flow'],r['penetration']):r for r in cells}
    def thresholds(key):
        return {str(q):next((p for p in PENS if all(table[q,k][key] for k in PENS if k>=p)),None) for q in FLOWS}
    qcrit=None
    for q in FLOWS:
        if not all(table[q,p]['joint_dominance'] for p in PENS):break
        qcrit=q
    return dict(complete=True,cells=cells,Q_crit=qcrit,p_W_star=thresholds('waiting_dominance'),
                p_joint_star=thresholds('joint_dominance'),
                definition='Vehicle-weighted two-seed cell means; complete paired populations; zero CWM-DAG ICV collisions. Q_crit is the contiguous all-p joint-dominance prefix. Thresholds require every tested higher penetration to pass. No interpolation beyond the grid.')
