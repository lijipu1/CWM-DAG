"""Reproducible, disjoint actor-counter ranges for episodic training workers.

The learner never executes environment actions, so loading its checkpoint in
each collector otherwise restarts the same actor random stream. This adapter
changes only the collection counter. Evaluation keeps its established stream;
parameters, optimizer, learner RNG and physical authority are unchanged.
"""
LEGACY = 'checkpoint_counter_v1'
FRESH = 'global_episode_counter_v1'
STRIDE = 2**32


def resolve_contract(previous, requested, revision_note):
    previous = previous or LEGACY
    if previous not in (LEGACY, FRESH):
        raise ValueError('Unknown exploration random-stream contract')
    selected = FRESH if requested else previous
    if selected != previous and not revision_note:
        raise ValueError('Exploration stream change requires an explicit revision note')
    return selected


def prepare(agent, spec, mode):
    contract = spec.get('policy_rng_contract', LEGACY)
    if contract not in (LEGACY, FRESH) or mode not in ('train', 'eval'):
        raise ValueError('Invalid policy random-stream contract or mode')
    restored = int(agent.n_actions)
    episode = None
    start = restored
    if contract == FRESH and mode == 'train':
        episode = spec.get('global_training_episode')
        if type(episode) is not int or not 1 <= episode < 2**31:
            raise ValueError('Fresh exploration requires a positive global training episode')
        start = episode * STRIDE
        with agent.n_actions.lock:
            agent.n_actions.value = start
    return dict(contract=contract, mode=mode, model_seed=spec['model_seed'],
                global_training_episode=episode, restored_action_counter=restored,
                start=start, range_size=STRIDE if episode is not None else None)


def finish(agent, record, frames):
    end = int(agent.n_actions)
    calls = end - record['start']
    if calls != frames or calls < 1:
        raise ValueError('Actor RNG counter differs from recorded interaction frames')
    if record['range_size'] is not None and calls >= record['range_size']:
        raise ValueError('Actor RNG exhausted its reserved episode range')
    return dict(record, end=end, calls=calls)


def valid_training_record(meta, contract, episode):
    if contract == LEGACY:
        return True  # Historical immutable records predate stream metadata.
    if contract != FRESH or type(episode) is not int or not 1 <= episode < 2**31:
        return False
    r = meta.get('policy_rng', {})
    return (r.get('contract') == FRESH and r.get('mode') == 'train'
            and r.get('global_training_episode') == episode
            and r.get('start') == episode * STRIDE
            and r.get('range_size') == STRIDE
            and r.get('calls') == meta.get('frames')
            and isinstance(r.get('calls'), int) and 0 < r['calls'] < STRIDE
            and r.get('end') == r['start'] + r['calls'])
