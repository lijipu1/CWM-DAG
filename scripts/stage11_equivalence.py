"""Compare paired physical outputs, excluding only execution provenance."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from scripts.stage11_benchmark import OUT, EVIDENCE, case_name, sha, write
from scripts.stage11_metrics import individual

PROVENANCE = {'seconds', 'controller_sha256', 'completion_sha256', 'source_sha256'}


def compare(case, method, group, reference='scan'):
    a = individual((case, method, reference))
    b = individual((case, method, group))
    assert a is not None and b is not None
    differences = {k: [a.get(k), b.get(k)] for k in set(a) | set(b)
                   if k not in PROVENANCE and a.get(k) != b.get(k)}
    files = {}
    for name in ('vehicle_summary.csv', 'vehicle_trajectory.csv', 'global_state.csv',
                 'ssm.xml', 'collisions.xml'):
        paths = [OUT/g/case_name(case)/method/'pair/controlled'/name for g in (reference, group)]
        hashes = [sha(p) for p in paths]
        # SUMO XML comments contain timestamps and output directory names.
        equal = (ET.tostring(ET.parse(paths[0]).getroot()) ==
                 ET.tostring(ET.parse(paths[1]).getroot())) if name.endswith('.xml') else hashes[0] == hashes[1]
        files[name] = dict(sha256=hashes, content_identical=equal)
    result = dict(case=case, method=method, reference=reference, group=group,
                  scientific_metrics_identical=not differences, differences=differences,
                  files=files, passed=not differences and all(v['content_identical'] for v in files.values()),
                  excluded_provenance=sorted(PROVENANCE),
                  reference_seconds=a['seconds'], candidate_seconds=b['seconds'])
    write(EVIDENCE/'equivalence'/f'{group}_{case_name(case)}_{method}.json', result)
    return result
