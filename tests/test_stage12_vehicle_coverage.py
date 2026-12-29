from scripts.stage12_conformal import vehicle_counts,summarize_vehicle_coverage


def test_repeated_successes_cannot_hide_one_vehicle_failure():
    result=vehicle_counts({'many':[True]*99+[False],'single':[True]},set(),.995)
    assert result['observed_vehicles']==2
    assert result['covered']==1 and result['empirical_coverage']==.5


def test_censoring_preserves_known_failure_and_bounds_unknown_vehicles():
    result=vehicle_counts({'a':[True],'b':[True,False],'c':[True],'d':[False]}, {'c','d','e'},.95)
    assert result['total_vehicles']==5 and result['observed_vehicles']==3
    assert result['known_failed_vehicles']==2 and result['censored_vehicles']==2
    assert result['coverage_lower_with_censoring']==.2
    assert result['coverage_upper_with_censoring']==.6


def test_pooling_keeps_vehicle_units_separate_between_cases():
    first=vehicle_counts({'same':[True],'other':[False]},set(),.95)
    second=vehicle_counts({'same':[True]},set(),.95)
    keys=('occupancy','ncf_native','ncf_controlled','ncf_joint')
    result=summarize_vehicle_coverage([
        dict(case=[800,.6,3101],vehicle_coverage={k:first for k in keys}),
        dict(case=[1000,.8,3102],vehicle_coverage={k:second for k in keys})])
    assert result['ncf_joint']['Overall']['observed_vehicles']==3
    assert result['ncf_joint']['Overall']['empirical_coverage']==2/3
