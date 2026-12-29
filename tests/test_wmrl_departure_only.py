import numpy as np
from scripts.wmrl_adapt_policy_readout import prepare_parameters


def test_departure_only_keeps_cost_function_and_clipping_coordinates_exact():
    old=dict(mean=np.array([1.,2.,3.]),scale=np.array([.2,.3,.4]),
             cost_w0=np.arange(6.).reshape(3,2),cost_b0=np.array([2.,3.]),
             exit_w0=np.ones((3,2)),exit_b0=np.zeros(2))
    params,mean,scale=prepare_parameters(old,np.array([100.,200.,300.]),np.ones(3)*10,True)
    for key,value in params.items():np.testing.assert_array_equal(value,old[key])
    np.testing.assert_array_equal(mean,old['mean']);np.testing.assert_array_equal(scale,old['scale'])
    x=np.array([[999.,-999.,.7]])
    before=np.clip((x-old['mean'])/old['scale'],-20,20)@old['cost_w0']+old['cost_b0']
    after=np.clip((x-mean)/scale,-20,20)@params['cost_w0']+params['cost_b0']
    np.testing.assert_array_equal(before,after)


def test_normalization_rebase_is_not_equivalent_after_clipping():
    old=dict(mean=np.array([0.]),scale=np.array([1.]),cost_w0=np.array([[1.]]),
             cost_b0=np.array([0.]),exit_w0=np.array([[2.]]),exit_b0=np.array([1.]))
    x=np.array([[30.]])
    rebased,mean,scale=prepare_parameters(old,np.array([10.]),np.array([2.]))
    unchanged,pm,ps=prepare_parameters(old,np.array([10.]),np.array([2.]),preserve_normalization=True)
    for head in ('cost','exit'):
        before=np.clip((x-old['mean'])/old['scale'],-20,20)@old[head+'_w0']+old[head+'_b0']
        after=np.clip((x-mean)/scale,-20,20)@rebased[head+'_w0']+rebased[head+'_b0']
        preserved=np.clip((x-pm)/ps,-20,20)@unchanged[head+'_w0']+unchanged[head+'_b0']
        assert not np.allclose(before,after)
        np.testing.assert_array_equal(before,preserved)
