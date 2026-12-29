import importlib.util
import json
from pathlib import Path


def test_prompt_encodes_all_recent_costs_and_failures_without_information_loss(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('mastery_teacher_test',root/'scripts/wmrl_train_mastery.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    rows=[]
    for i in range(40):
        path=tmp_path/str(i);path.mkdir()
        meta=dict(vehicles_observed=20+i,recorded_costs=[i+.123456789,.2,3.],
            termination_reason='supervisor_stop' if i%3==0 else 'all_arrived',
            pair_supervision_passed=i%3!=0)
        (path/'replay.json').write_text(json.dumps(meta))
        rows.append(dict(stage=3,scenario_variant=i%4,collection=str(path),
            pair_passed=meta['pair_supervision_passed'],
            termination_reason=meta['termination_reason'],interaction_frames=1700+i))
    prompt=runner.teacher_prompt(3,rows)
    context=json.loads(prompt.split('Context:\n',1)[1])
    def decode(table):return [dict(table['shared'], **dict(zip(table['columns'],values))) for values in table['rows']]
    costs=decode(context['observed_training_costs'])
    assert costs==runner.teacher_evidence(3,rows)
    assert len(costs)==36 and any(not x['original_supervision_passed'] for x in costs)
    completed=decode(context['completed_training'])
    fields=('scenario_variant','pair_passed','termination_reason','interaction_frames')
    assert completed==[{key:r[key] for key in fields} for r in rows[-12:]]
    assert len(context['variants'])==4
    assert set(sum([v['training_seed_family'] for v in context['variants']],[]))==runner.TRAIN
    assert decode(runner.columnar_records([{'v': True}]*36, ['v'])) == [{'v': True}]*36
    for stage in range(len(runner.STAGES)):
        settings=json.loads(runner.teacher_prompt(stage,[]).split('Context:\n',1)[1])
        for index,entry in enumerate(settings['variants']):
            recovered={**settings['shared_variant_settings'],**entry}
            groups=recovered.pop('movement_groups')
            recovered['movement_probabilities']={m:g['probability'] for g in groups for m in g['movements']}
            expected=runner.domain(stage,index)
            if stage>=3:
                expected['training_seed_family']=runner.training_seed_families(sorted(runner.TRAIN))[index]
            assert recovered==expected


def test_pending_teacher_record_keeps_original_prompt_and_choice(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('mastery_teacher_saved_test',root/'scripts/wmrl_train_mastery.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    path=tmp_path/'teacher_002.json'
    path.write_text(json.dumps(dict(stage=1,block=2,prompt='original evidence',focus_variant=3)))
    before=path.read_bytes()
    assert runner.teacher(tmp_path,1,2,[],'http://unused')==3
    assert path.read_bytes()==before
