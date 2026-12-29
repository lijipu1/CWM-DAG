from src.wmrl.mastery_resume import curriculum_cadence


def test_split_runs_preserve_evaluation_and_rotate_retention_after_guard_reset():
    uninterrupted=[curriculum_cadence(123+i,i) for i in range(1,38)]
    segmented=[]
    previous=0
    for end in (9,21,33,37):
        segmented.extend(curriculum_cadence(123+previous+local,previous+local)
                         for local in range(1,end-previous+1))
        previous=end
    assert segmented==uninterrupted
    evaluations=[(124+i,c) for i,c in enumerate(segmented) if c['evaluate']]
    assert [n for n,_ in evaluations]==[135,147,159]
    assert [c['retention_variant'] for _,c in evaluations]==[3,0,1]
    # The previous implementation reused segment-local count=3 for each of
    # these checks and therefore kept testing direction zero after restart.
    assert len({c['retention_variant'] for _,c in evaluations})==3


def test_evaluated_posterior_survives_next_update_and_stage_transition():
    for global_episode,stage_episode in [(135,12),(147,24),(159,36)]:
        assert curriculum_cadence(global_episode,stage_episode)['evaluate']
        assert curriculum_cadence(global_episode+1,stage_episode+1)['keep_previous_context']
        assert not curriculum_cadence(global_episode+2,stage_episode+2)['keep_previous_context']
    assert curriculum_cadence(148,1)['keep_previous_context']
    # A global multiple of twelve need not be an evaluation after a repair.
    assert not curriculum_cadence(132,9)['evaluate']
    assert not curriculum_cadence(133,10)['keep_previous_context']
