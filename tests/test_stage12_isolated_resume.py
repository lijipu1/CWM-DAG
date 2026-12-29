"""Exercise memory-triggered signals without creating or signaling processes."""
from contextlib import nullcontext
from unittest.mock import Mock,call
import signal
import pytest
from scripts import stage12_resume_isolated as resume
from scripts import stage12_latency


def setup_attempt(monkeypatch,tmp_path,polls,memory,active,returncode):
    (tmp_path/'logs').mkdir()
    monkeypatch.setattr(resume,'EVIDENCE',tmp_path)
    monkeypatch.setattr(resume,'OUT',tmp_path)
    monkeypatch.setattr(resume,'reserve_memory',lambda:None)
    monkeypatch.setattr(stage12_latency,'assert_isolated',lambda:None)
    monkeypatch.setattr(resume,'worker_admission',lambda:nullcontext())
    monkeypatch.setattr(resume,'event',Mock())
    monkeypatch.setattr(resume.time,'sleep',lambda _:None)
    monkeypatch.setattr(resume,'available_memory_kb',Mock(side_effect=memory))
    monkeypatch.setattr(resume,'simulations',Mock(side_effect=[[]]+active))
    child=Mock(pid=777)
    child.poll.side_effect=polls
    child.wait.return_value=returncode
    monkeypatch.setattr(resume.subprocess,'Popen',Mock(return_value=child))
    kill=Mock();monkeypatch.setattr(resume.os,'kill',kill)
    return kill


def test_interrupt_owned_worker_then_release_failed_dispatcher(monkeypatch,tmp_path):
    kill=setup_attempt(monkeypatch,tmp_path,[None,None,None,1],
        [53_000_000,50_000_000,50_000_000],[[101],[101],[]],1)
    assert resume.latency_attempt() is False
    assert kill.call_args_list==[call(777,signal.SIGSTOP),call(101,signal.SIGINT),call(777,signal.SIGCONT)]


def test_completed_attempt_never_signals(monkeypatch,tmp_path):
    kill=setup_attempt(monkeypatch,tmp_path,[None,0],[57_000_000],[[]],0)
    assert resume.latency_attempt() is True
    kill.assert_not_called()


def test_unexpected_failure_is_not_silently_retried(monkeypatch,tmp_path):
    kill=setup_attempt(monkeypatch,tmp_path,[1,1],[],[[]],1)
    with pytest.raises(RuntimeError,match='Unexpected latency failure'):
        resume.latency_attempt()
    kill.assert_not_called()
