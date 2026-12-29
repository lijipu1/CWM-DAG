"""Preserve unsafe interaction and complete learning state for an explicit repair."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def safety_findings(directory):
    path = Path(directory)/'comparison.json'
    controlled = json.loads(path.read_text())['controlled']
    return {key:int(controlled[key]) for key in ('collision_count','teleport_count')
            if controlled[key] != 0}


def record_pause(run, collection, reason):
    """Called after the learner and progress are saved, before further collection."""
    run, collection = Path(run), Path(collection)
    state = json.loads((run/'status.json').read_text())
    if state['status'] not in ('execution_error','paused_for_safety_repair'):
        raise ValueError('Safety pause requires a stopped run state')
    findings = safety_findings(collection)
    if not findings or not reason:
        raise ValueError('A safety pause needs recorded evidence and a reason')
    paths = [run/'status.json',run/'training_progress.json',
             Path(state['latest_checkpoint']),collection/'comparison.json']
    evidence = dict(schema='completed_learning_safety_pause_v1',reason=reason,
                    collection=str(collection.resolve()),findings=findings,
                    artifacts={str(p.resolve()):digest(p) for p in paths})
    with (run/'safety_pause.json').open('x') as f:
        json.dump(evidence,f,indent=2)
    return evidence


def validate_pause(run):
    run = Path(run)
    evidence = json.loads((run/'safety_pause.json').read_text())
    state = json.loads((run/'status.json').read_text())
    required = {str(p.resolve()) for p in [run/'status.json',run/'training_progress.json',
        Path(state['latest_checkpoint']),Path(evidence['collection'])/'comparison.json']}
    if (evidence['schema'] != 'completed_learning_safety_pause_v1' or
            set(evidence['artifacts']) != required or not evidence['reason'] or
            not evidence['findings'] or evidence['findings'] != safety_findings(evidence['collection'])):
        raise ValueError('Invalid safety pause evidence')
    if any(digest(p) != sha for p,sha in evidence['artifacts'].items()):
        raise ValueError('Safety pause evidence changed')
    return evidence
