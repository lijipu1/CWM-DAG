"""Individual ICV limits used by the paired SUMO evaluator."""

PAIRED_INDIVIDUAL_LIMIT_S = 2.0


def paired_icv_regressions(rows, comparison):
    """Return scored ICVs that violate either individual gate after shield adjudication."""
    saved = comparison.get('safety_justified_regressions', {}).get('vehicle_ids')
    justified = None if saved is None else set(saved)
    failures = {}
    for row in rows:
        vehicle_id = row['vehicle_id']
        if row['vehicle_type'] != 'ICV':
            continue
        # Some older CSVs carry the adjudication on the row only.
        exempt = (str(row.get('safety_justified_regression', False)).lower() == 'true'
                  if justified is None else vehicle_id in justified)
        if exempt:
            continue
        wait = float(row['waiting_time_delta'])
        loss = float(row['time_loss_delta'])
        if wait > PAIRED_INDIVIDUAL_LIMIT_S or loss > PAIRED_INDIVIDUAL_LIMIT_S:
            failures[vehicle_id] = dict(movement=row.get('movement_id'), wait_extra_s=wait, time_loss_extra_s=loss)
    gates = comparison['supervision_gates']
    for gate, field in (('icv_individual_regression_limit', 'wait_extra_s'),
                        ('icv_individual_time_loss_regression_limit', 'time_loss_extra_s')):
        passed = all(row[field] <= PAIRED_INDIVIDUAL_LIMIT_S for row in failures.values())
        if gate in gates and passed != gates[gate]:
            raise ValueError(f'Paired vehicle rows disagree with saved supervision gate {gate}')
    return failures
