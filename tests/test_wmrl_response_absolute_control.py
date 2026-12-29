import copy
import pytest
from scripts.wmrl_adapt_action_dynamics import response_objective
from scripts.wmrl_compare_response_absolute import verify_protocols


def test_default_preserves_original_loss_and_metrics_and_control_keeps_paired_terms():
    metrics = dict(physical=3., control=2., survival=5., effect=7., control_effect=11., motion_effect=13.)
    absolute = 3+2+.2*5; paired = 5*7+11+13; loss = absolute+paired
    saved = copy.deepcopy(metrics)
    assert response_objective(loss, metrics) is loss
    assert response_objective(loss, metrics, 0.) == paired
    assert response_objective(loss, metrics, .5) == .5*absolute+paired
    assert response_objective(loss, metrics, 4.) == 4*absolute+paired
    assert metrics == saved


def test_control_rejects_data_module_budget_or_selection_changes():
    old = dict(response='original', steps=4000, selection='fixed', code_sha256={'scripts/wmrl_adapt_action_dynamics.py':'old', 'src/wmrl/rssm.py':'same'})
    new = copy.deepcopy(old); new.update(response='controlled', response_absolute_weight=0.)
    new['code_sha256']['scripts/wmrl_adapt_action_dynamics.py'] = 'new'
    assert len(verify_protocols(old, new, 0.)) == 3
    for name, value in [('steps', 3000), ('selection', 'changed')]:
        changed = copy.deepcopy(new); changed[name] = value
        with pytest.raises(ValueError, match='Uncontrolled'):
            verify_protocols(old, changed, 0.)
    new['code_sha256']['src/wmrl/rssm.py'] = 'modified'
    with pytest.raises(ValueError, match='Only'):
        verify_protocols(old, new, 0.)
