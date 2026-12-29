"""Equivalent stable Kahn ordering; IDs are graph bookkeeping only."""
from heapq import heappop,heappush


def constrained_order(order,edges):
    order=list(order)
    index={v.vehicle_id:i for i,v in enumerate(order)}
    if len(index)!=len(order):
        # Preserve the old helper's behavior for inputs outside the controller's
        # unique-vehicle contract, rather than silently narrowing its API.
        pending=list(order);result=[]
        while pending:
            ids={v.vehicle_id for v in pending}
            ready=next((v for v in pending if not any(b==v.vehicle_id and a in ids for a,b in edges)),None)
            if ready is None:raise ValueError('Reciprocal precedence cycle')
            result.append(ready);pending.remove(ready)
        return result
    successors=[set() for _ in order];degree=[0]*len(order)
    for source,target in edges:
        if source not in index or target not in index:continue
        a,b=index[source],index[target]
        if b not in successors[a]:successors[a].add(b);degree[b]+=1
    ready=[]
    for i,n in enumerate(degree):
        if n==0:heappush(ready,i)
    result=[]
    while ready:
        i=heappop(ready);result.append(order[i])
        for j in successors[i]:
            degree[j]-=1
            if degree[j]==0:heappush(ready,j)
    if len(result)!=len(order):raise ValueError('Reciprocal precedence cycle')
    return result


def install():
    from src.control import reciprocal_passby
    reciprocal_passby.constrained_order=constrained_order
