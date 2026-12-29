import json
from scripts.wmrl_train_verified_actor import training_anchor_weights


def test_complete_anchor_pool_keeps_all_audited_wins_and_excludes_harm_and_missing_evidence(tmp_path):
    cases=[dict(card=dict(case_id=str(i),verified_window_win=True)) for i in range(7)]
    rows=[]
    for i in range(6):
        rows.append(dict(case_id=str(i),accepted=True,all_vehicles_accounted=True,all_completed=True,collisions=[],
            full_episode=dict(time_loss_effect=-2,maximum_time_loss_effect=1,maximum_waiting_effect=0),
            icv=dict(time_loss_effect=-3 if i==5 else -1),hdv=dict(time_loss_effect=1 if i==5 else -1)))
    report=dict(teacher_continuation_matches_full_original=True,
        validation={k:True for k in ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')},results=rows)
    folder=tmp_path/'group';folder.mkdir();(folder/'completion_report.json').write_text(json.dumps(report))
    weights,audit=training_anchor_weights(cases,[tmp_path],physical_lane=True)
    assert set(weights)==set(map(str,range(6))) and sum(v>0 for v in weights.values())==5
    assert weights['5']==0 and '6' not in weights and audit['require_role_nonworsening']
