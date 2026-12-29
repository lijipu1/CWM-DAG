"""Incremental acyclic precedence insertion with exact original edge semantics."""


def accepted_edges(order, hard, proposals):
    index={v.vehicle_id:i for i,v in enumerate(order)}
    reach=[0]*len(index)
    accepted=[]
    def insert(edge):
        a,b=edge
        if a not in index or b not in index:
            accepted.append(edge)
            return True
        i,j=index[a],index[b]
        if i==j or reach[j] & (1<<i):
            return False
        extension=reach[j] | (1<<j)
        for k in range(len(reach)):
            if k==i or reach[k] & (1<<i):
                reach[k] |= extension
        accepted.append(edge)
        return True
    for edge in hard:
        if not insert(edge):
            raise ValueError('Reciprocal precedence cycle')
    for edge in proposals:
        insert(edge)
    return accepted
