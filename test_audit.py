"""Corrupt disposable copies only. Each false record must trigger a specific failure."""
from tempfile import TemporaryDirectory
from pathlib import Path
import contextlib, gzip, io, json, torch
from train import main
from audit import audit, AuditError, decision, require
from selector import choose

def test():
    b=dict(plain_success=1,blocked_success=.8,plain_cost=20,blocked_cost=30)
    for changes,pairs,expected in [({},1,False),({'blocked_cost':29},0,False),
            ({'plain_success':.96,'blocked_success':1.0},1,False),
            ({'plain_success':.98,'blocked_success':1.0},1,True),
            ({'blocked_cost':29},1,True)]:
        require(decision(b,{**b,**changes},pairs)[0]==expected,'gate boundary')
    for sign in [-1,1]:
        hist=[dict(arm='front',reward=sign*.05),dict(arm='ends',reward=-sign*.05)]
        require(choose(hist,True)[0]==('front' if sign>0 else 'ends'),'feedback has no effect')
    with TemporaryDirectory() as d:
        path=Path(d)/'run'
        def check():
            with contextlib.redirect_stdout(io.StringIO()):audit(path,small=True)
        with contextlib.redirect_stdout(io.StringIO()):main(path,True)
        check()
        print('PASS: clean small run, feedback reversal and acceptance boundaries')
        def reject(file,edit,expected):
            p=path/file
            orig=p.read_bytes()
            try:
                edit(p)
                check()
            except AuditError as exc:
                require(expected in str(exc),f'unexpected failure: {exc}')
                print('DETECTED:',exc)
            else:raise RuntimeError('accepted corruption: '+file)
            finally:p.write_bytes(orig)
        def bad_sampler(p):
            j=json.loads(p.read_text())
            j[6]['sampler_id']='false'
            p.write_text(json.dumps(j))
        def bad_weight(p):
            sd=torch.load(p,weights_only=True)
            sd['4.bias']+=1
            torch.save(sd,p)
        def bad_pair(p):
            a=list(map(json.loads,gzip.decompress(p.read_bytes()).splitlines()))
            t=next(t for r in a for t in r['trials'])
            t['sign']=1 if t['sign']!=1 else -1
            p.write_bytes(gzip.compress(('\n'.join(map(json.dumps,a))+'\n').encode()))
        def reject_gate(p):
            import csv
            with p.open(newline='') as f:r=list(csv.reader(f))
            k=r[0].index('accepted')
            r[1][k]=str(1-int(r[1][k]))
            with p.open('w',newline='') as f:csv.writer(f).writerows(r)
        reject('7_F1.jsonl.gz',bad_pair,'feedback')
        reject('7_F1.pt',bad_weight,'tensor')
        reject('lineage.json',bad_sampler,'sampler_id')
        reject('rounds.csv',reject_gate,'accepted')
        print('PASS: all four corruptions rejected')
if __name__=='__main__':test()

