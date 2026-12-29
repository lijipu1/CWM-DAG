"""Unbiased replay estimates for sparse, importance-weighted terminal rewards."""
import numpy as np


def denominators(weights, roles, terminal, targets, domain):
    """Fixed denominators from training data only; never a random batch ratio."""
    w = np.asarray(weights, np.float64)
    r = np.asarray(roles, np.float64)
    e = np.asarray(terminal, np.float64)
    terminal_roles = r * (w * e)[:, None]
    cost = np.r_[terminal_roles.sum(0),
                 np.sum(terminal_roles[:, 2] * (targets[:, 2] > 0))]
    # cost order: ICV amount, ICV tail, HDV occurrence, positive HDV amount.
    domains=np.unique(domain)
    if not np.array_equal(domains,np.arange(len(domains))):
        raise ValueError('Training domain indices must be consecutive from zero')
    population = np.stack([(r * (w * (domain == d))[:, None]).sum(0)
                           for d in domains])
    if np.any(cost <= 0) or np.any(population <= 0) or w.sum() <= 0:
        raise ValueError('Every supervised training population must be present')
    return dict(cost=cost, hazard=w.sum(), population=population, rows=len(w))


def event_sample(rng, terminal_indices, positive_indices, rows, batch_size):
    """Half uniform, quarter terminal, quarter positive HDV; exact p/q weights.

    Sampling changes variance, not the weighted replay target. Retain the
    original extraction weights in the objective in addition to this correction.
    """
    if batch_size % 4 or not len(terminal_indices) or not len(positive_indices):
        raise ValueError('Need a multiple-of-four batch and both event strata')
    indices = np.r_[rng.integers(rows, size=batch_size // 2),
                    rng.choice(terminal_indices, size=batch_size // 4),
                    rng.choice(positive_indices, size=batch_size // 4)]
    q = (.5 / rows + .25 * np.isin(indices, terminal_indices) / len(terminal_indices)
         + .25 * np.isin(indices, positive_indices) / len(positive_indices))
    return indices, (1 / (rows * q)).astype(np.float32)


def fixed_average(values, weights, denominator, rows, xp):
    """Unbiased estimate after p/q and original inclusion weights are applied."""
    return xp.mean(values * weights) * rows / denominator


def seed_risk_weights(weights,roles,targets,domain,seeds,floor_fraction=.25):
    """Coefficients for an auxiliary equal-domain/seed/role training risk.

    All population losses remain in the caller. Seeds select loss statistics,
    never network inputs. A training-domain floor avoids exploding scales when
    one seed has almost no cost; no development labels determine these scales.
    """
    w=np.asarray(weights,np.float64);r=np.asarray(roles,np.float64)
    coefficients=np.zeros_like(roles,np.float32);statistics={}
    domains=np.unique(domain)
    for d in domains:
        take=domain==d;members=np.unique(seeds[take])
        count=(r[take]*w[take,None]).sum(0)
        zero=(r[take]*w[take,None]*targets[take]**2).sum(0)/count
        for seed in members:
            chosen=take&(seeds==seed);c=(r[chosen]*w[chosen,None]).sum(0)
            if np.any(c<=0):raise ValueError('Missing measured training seed/role population')
            scale=(r[chosen]*w[chosen,None]*targets[chosen]**2).sum(0)/c
            scale=np.maximum(scale,floor_fraction*zero)
            if np.any(scale<=0):raise ValueError('Nonpositive training reward scale')
            coefficients[chosen]=len(w)/(len(domains)*len(members)*3*c*scale)
            statistics[f'{int(d)}:{int(seed)}']=dict(contexts=c.tolist(),scale=scale.tolist())
    return coefficients,statistics
