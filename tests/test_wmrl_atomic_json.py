import json
from scripts import wmrl_atomic_json as A


def test_readers_see_complete_old_state_until_atomic_publication(tmp_path,monkeypatch):
    p=tmp_path/'state.json';p.write_text('{"status":"running"}')
    replace=A.os.replace
    def observe(source,destination):
        assert json.loads(p.read_text())=={'status':'running'}
        assert json.loads(source.read_text())=={'status':'complete','values':list(range(10000))}
        replace(source,destination)
    monkeypatch.setattr(A.os,'replace',observe)
    A.write(p,dict(status='complete',values=list(range(10000))))
    assert json.loads(p.read_text())['status']=='complete'
    assert list(tmp_path.iterdir())==[p]
