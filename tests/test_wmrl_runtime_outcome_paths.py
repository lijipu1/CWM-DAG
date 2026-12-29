import copy
import pytest
from scripts.wmrl_resume_zero_policy_runtime import comparable_outcomes


def test_only_verified_artifact_locations_are_normalized(tmp_path):
    reports=[]
    for name in ('old','new'):
        pair=tmp_path/name;report={}
        for role,directory in (('controlled','controlled'),('native','native_baseline')):
            artifact=pair/directory/'ssm.xml';artifact.parent.mkdir(parents=True);artifact.write_text('<ssm/>')
            report[role]=dict(mean_delay=2.,surrogate_safety=dict(source_file=str(artifact),minimum_pet=1.5,
                raw_sumo_ssm=dict(source_file=str(artifact),events=3)))
        reports.append((pair,report))
    left=comparable_outcomes(reports[0][1],reports[0][0]);right=comparable_outcomes(reports[1][1],reports[1][0])
    assert left==right
    changed=copy.deepcopy(reports[1][1]);changed['controlled']['surrogate_safety']['minimum_pet']=1.4
    assert comparable_outcomes(changed,reports[1][0])!=left
    wrong=copy.deepcopy(reports[1][1]);wrong['controlled']['surrogate_safety']['source_file']=reports[0][1]['controlled']['surrogate_safety']['source_file']
    with pytest.raises(ValueError,match='Unexpected'):comparable_outcomes(wrong,reports[1][0])
