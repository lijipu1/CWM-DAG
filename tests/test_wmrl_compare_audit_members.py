import copy
import numpy as np
import pytest
from scripts.wmrl_compare_audit_members import compare


def test_paired_cluster_comparison_checks_case_identity_and_targets():
    before=[]
    for seed in range(1061,1073):
        row=dict(seed=seed,flow=1000,time=250,option='rush',source='verified',name=str(seed),overflow=0)
        for field in ('initial_cohort','population','start_population','arrival_population'):
            row[field]=dict(effect_mse=np.ones((3,2)).tolist(),zero_effect_mse=np.ones((3,2)).tolist())
        before.append(row)
    after=copy.deepcopy(before)
    for row in after:
        for field in ('initial_cohort','population','start_population','arrival_population'):
            row[field]['effect_mse']=(np.ones((3,2))*.5).tolist()
    result=compare(before,list(reversed(after)))
    np.testing.assert_array_equal(result['fields']['population']['seed_bootstrap95_mse_difference'],np.full((2,3,2),-.5))
    bad=copy.deepcopy(after);bad[0]['population']['zero_effect_mse'][0][0]=2
    with pytest.raises(ValueError,match='targets'):compare(before,bad)
    with pytest.raises(ValueError,match='population'):compare(before,after[:-1])
