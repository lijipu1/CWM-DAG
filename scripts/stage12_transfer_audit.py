"""Audit copy-time receipts, rehash critical results, and check scratch cleanup.

This is deliberately not described as a fresh checksum of every large trajectory.
Trajectories were checked during transfer and lossless compression by the workers.
"""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write


def main():
    protect_worker();wait_for_memory()
    master_path=EVIDENCE/'trc_stage12_master_results.json'
    master=json.loads(master_path.read_text());assert master['complete']
    expected=dict(scan=720,m2_sota=13*len(master['benchmark_cases']),
        m2_calibration=24,m2_latency=70,m2_training=72)
    if master.get('baseline_action_contract_revision'):expected['rl_contract_validation']=36
    critical=('pair/controlled/vehicle_summary.csv','pair/controlled/collisions.xml',
              'pair/controlled/simulation_command.json')
    errors=[];records=[];counts={};checks=0
    for group,number in expected.items():
        paths=sorted((OUT/group).glob('*/*/complete.json'));counts[group]=len(paths)
        if len(paths)!=number:errors.append(dict(group=group,kind='run_count',expected=number,observed=len(paths)))
        for completion in paths:
            directory=completion.parent;receipt_path=directory/'copy_verification.json'
            if not receipt_path.exists():
                errors.append(dict(path=str(directory.relative_to(ROOT)),kind='missing_copy_receipt'));continue
            receipt=json.loads(receipt_path.read_text())
            if receipt.get('verified') is not True:errors.append(dict(path=str(receipt_path.relative_to(ROOT)),kind='copy_not_verified'))
            scratch=Path(receipt['scratch_path'])
            if not scratch.is_relative_to('/tmp/stage12_work') or scratch.exists():
                errors.append(dict(path=str(directory.relative_to(ROOT)),kind='scratch_not_clean',scratch=str(scratch)))
            hashes={}
            for name in critical:
                path=directory/name
                digest=sha(path) if path.exists() else None;hashes[name]=digest;checks+=1
                if digest is None or digest!=receipt['sha256'].get(name):
                    errors.append(dict(path=str(path.relative_to(ROOT)),kind='critical_checksum'))
            archive=directory/'trajectory_archive.json'
            if archive.exists():
                proof=json.loads(archive.read_text())
                if proof['original_sha256']!=receipt['sha256'].get('pair/controlled/vehicle_trajectory.csv'):
                    errors.append(dict(path=str(archive.relative_to(ROOT)),kind='trajectory_archive_original_checksum'))
            records.append(dict(path=str(directory.relative_to(ROOT)),completion_sha256=sha(completion),
                receipt_sha256=sha(receipt_path),critical_sha256=hashes,
                copy_receipt_file_count=len(receipt['sha256']),scratch_removed=not scratch.exists(),
                trajectory_archive_receipt_sha256=sha(archive) if archive.exists() else None))
    scratch_root=Path('/tmp/stage12_work')
    remaining_scratch_files=[str(p) for p in scratch_root.rglob('*') if p.is_file()] if scratch_root.exists() else []
    if remaining_scratch_files:errors.append(dict(kind='remaining_stage12_scratch_files',count=len(remaining_scratch_files)))
    report=dict(passed=not errors,master_sha256=sha(master_path),analysis_sha256=sha(__file__),
        expected_runs=expected,observed_runs=counts,critical_file_checks=checks,records=records,errors=errors,
        remaining_scratch_files=remaining_scratch_files,
        scope='Current official grid, viable-domain new runs, disjoint audit, isolated latency and revised training. Copy-time SHA receipts are checked and three critical result files per episode are rehashed now. Large trajectory files are not all reread; worker transfer/compression proofs remain the evidence for them.')
    write(EVIDENCE/'transfer_cleanup_audit.json',report)
    print(json.dumps(dict(passed=report['passed'],runs=len(records),critical_file_checks=checks,errors=errors)))
    assert not errors,'Transfer or cleanup evidence requires investigation'


if __name__=='__main__':main()
