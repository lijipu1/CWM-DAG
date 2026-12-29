"""Fresh-data training and development-only paired evaluation, with saved commands."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / 'outputs/v663_source_preclip_collection_20260919'
CONFIG = 'configs/curriculum/v642_atomic_ownership_training.yaml'
WORLD = 'outputs/v419_verified_follower_on_policy_training_20260915/iteration_0000/world_model/best_checkpoint'
ACTOR = 'outputs/v609_low_penetration_bounded_ppo_20260918/epoch_12'


def run(command, log):
    print(json.dumps({'command': command, 'log': str(log)}), flush=True)
    with log.open('w') as stream:
        subprocess.run([sys.executable, *command], cwd=ROOT, env=os.environ,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    import yaml
    config = yaml.safe_load((ROOT / CONFIG).read_text())
    deadline = time.monotonic() + 1800
    while not all((COLLECTION / f'seed{s}/on_policy_manifest.json').exists()
                  for s in config['train_seeds']):
        if time.monotonic() > deadline:
            raise TimeoutError('Fresh collection incomplete; refusing partial-seed training')
        time.sleep(10)
    for version, aggregation in [('v664', 'mean_cvar10')]:
        output = f'outputs/{version}_fresh_episode_reward_ppo_20260919'
        run(['scripts/192_train_v39_real_closed_loop_ppo.py', '--config', CONFIG,
             '--collection', str(COLLECTION), '--actor', ACTOR, '--world-model', WORLD,
             '--output', output, '--epochs', '12', '--learning-rate', '0.00005',
             '--maximum-kl', '.01', '--kl-estimator', 'exact_censored',
             '--trainable-scope', 'output_head', '--reward-source', 'exact_icv_time_loss',
             '--time-loss-aggregation', aggregation, '--reward-discount', '1',
             '--cost-contract', 'efficiency_first', '--fixed-reward-scale', '1',
             '--enable-native-free-flow-handoff', '--preclip-residual-exploration'], Path(f'/tmp/ii_{version}_train.log'))
        summary = json.loads((ROOT / output / 'training_summary.json').read_text())
        run(['scripts/163_run_v39_fixed_penetration_paired_matrix.py',
             '--output', f'outputs/{version}_development_pairs_20260919',
             '--curriculum-config', CONFIG, '--world-model', WORLD,
             '--actor', summary['final_checkpoint'], '--penetrations', '.4', '.6', '.8', '1.0',
             '--seeds', '42', '73'], Path(f'/tmp/ii_{version}_development.log'))


if __name__ == '__main__':
    main()
