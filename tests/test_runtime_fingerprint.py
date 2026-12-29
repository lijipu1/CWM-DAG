import importlib.util
from pathlib import Path


def test_secondary_configuration_mutation_is_included_in_runtime_fingerprint(tmp_path):
    source = Path(__file__).resolve().parents[1]/'scripts/run_parallel_historical_matrix.py'
    spec = importlib.util.spec_from_file_location('matrix_fingerprints',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contents = {'run_evaluation.py':'# entry',
        'scripts/163_run_v39_fixed_penetration_paired_matrix.py':'# evaluation',
        'configs/historical_v348.yaml':'coordination: {}',
        'configs/rule_baseline_reservation.yaml':'coordination: {minimum_pet: 2.0}'}
    for name,text in contents.items():
        target=tmp_path/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(text,encoding='utf-8')
    before=module.fingerprint(tmp_path)
    key='configs/rule_baseline_reservation.yaml'
    (tmp_path/key).write_text('coordination: {minimum_pet: 1.5}',encoding='utf-8')
    after=module.fingerprint(tmp_path)
    assert set(before)==set(contents)
    assert [key for key in before if before[key]!=after[key]]==[key]
