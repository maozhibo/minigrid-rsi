"""Check split isolation, re-execute archived decisions, reproduce all test metrics."""
from pathlib import Path
import gzip, json, sys
from collections import Counter
import torch
from analyze import rows
from train import maps, predictor, network, accept, aggregate, save_csv
from world import run, state, reset, metric


def load(path):
    m = network()
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m


def diagnose(r, policy):
    first = r['log'][0]
    pick = next((d for d in r['log'] if d['s'][-1]=='ball' and d['name']=='drop'),None)
    # Counterfactual readout only. No action in this probe feeds back to training.
    x = [row.copy() for row in first['xs']]
    for a in x:
        a[6] = 0.
    scores = [v+0.6*a[0]-.3*a[11]-1.2*a[12] for v,a in zip(policy(x),x)]
    j = max(range(len(scores)),key=scores.__getitem__)
    return dict(returns_ball=int(bool(pick and pick['target']==r['initial'][5])),
                picks_ball_without_flag=int(first['candidates'][j][2]=='ball'),
                pickups=sum(d['name']=='ball' for d in r['log']))


def verify(root):
    split = json.loads((root/'maps.json').read_text())
    assert json.loads(json.dumps(maps())) == split
    tasks = [t for part in split.values() for t in part]
    assert len({state(reset(*t)) for t in tasks}) == len(tasks) == 600
    valid = rows(root/'validation.csv')
    summary = rows(root/'rounds.csv')
    assert len(summary)==30 and len(valid)==3000
    for g in 'FC':
        for seed in ['7','17','27']:
            parent = '0'
            prev = aggregate([{k:int(v) if k!='kind' else v for k,v in r.items()}
                              for r in rows(root/'baseline_val.csv')])
            for t in range(1,6):
                stat, = [r for r in summary if (r['group'],r['seed'],r['round'])==(g,seed,str(t))]
                assert stat['parent']==parent and stat['sampler']==('0' if g=='F' else parent)
                sub = [r for r in valid if (r['group'],r['seed_run'],r['iteration'])==(g,seed,str(t))]
                ss = aggregate([{k:int(v) if k!='kind' and k!='group' else v for k,v in r.items()} for r in sub])
                ok = accept(prev,ss)
                assert int(ok)==int(stat['accepted'])
                if ok:
                    parent, prev = str(t), ss
                assert parent == stat['chosen']
                with gzip.open(root/f'{seed}_{g}{t}.jsonl.gz','rt') as f:
                    recs = list(map(json.loads, f))
                assert [r['base']['task'] for r in recs] == split['train'][(t-1)*40:t*40]
                assert sum(len(r['pairs']) for r in recs)==int(stat['samples'])
                for rec in recs:
                    b = rec['base']
                    pairs = []
                    for trial in rec['trials']:
                        d = b['log'][trial['at']]
                        assert trial['actions'][:d['at']] == b['actions'][:d['at']]
                        assert d['j'] != trial['alt']
                        x,y = [(r['success'],-r['cost']) for r in (b,trial)]
                        assert trial['sign']==int(y>x)-int(y<x)
                        if x != y:
                            pair = [d['xs'][d['j']], d['xs'][trial['alt']]]
                            pairs.append(pair if x>y else pair[::-1])
                    assert pairs==rec['pairs']
                # Physical replay of one blocked training prefix and its branch per round.
                b = recs[1]['base']
                pol = predictor(load(root/(seed+'_'+('0' if stat['sampler']=='0' else g+stat['sampler'])+'.pt')))
                trial = recs[1]['trials'][-1]
                raw = run(b['task'],pol)
                assert raw['actions']==b['actions']
                i = trial['at']
                d = raw['log'][i]
                alt = run(b['task'],pol,force=(b['actions'][:d['at']],d['s'],trial['alt'],
                         [a['picked'] for a in raw['log'][:i]]))
                assert alt['actions']==trial['actions']
            kept = load(root/f'{seed}_{g}.pt')
            selected = load(root/f'{seed}_{g}{parent}.pt')
            assert all(torch.equal(a,b) for a,b in zip(kept.parameters(),selected.parameters()))
    print('Split, 30 version decisions, all preferences and sampled replays passed.',flush=True)
    tests = rows(root/'test.csv')
    assert len(tests)==3300
    probes=[]
    for group in 'ABFCD':
        for seed in (['0'] if group in 'AD' else ['7','17','27']):
            pol = predictor(load(root/f'{seed}_{group}.pt')) if seed!='0' else None
            subset = [r for r in tests if (r['group'],r['seed_run'])==(group,seed)]
            assert [[r['kind'],int(r['seed'])] for r in subset]==split['test']
            for row in subset:
                r = run((row['kind'],int(row['seed'])),pol,group=='D')
                assert all(str(v)==row[k] for k,v in metric(r).items())
                if pol and row['kind']=='blocked':
                    probes.append(dict(group=group,seed_run=seed,seed=row['seed'],**diagnose(r,pol)))
    save_csv(root/'probe.csv',probes)
    for g in 'BFC':
        print(g,Counter({k:sum(r[k] for r in probes if r['group']==g) for k in list(probes[0])[3:]}))
    print('All 3300 frozen test records match re-execution.')


if __name__ == '__main__':
    if not __debug__:raise SystemExit('Please run without -O; legacy probe checks require assertions.')
    from audit import audit, audit_selector
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
    details,counts=audit(root)
    if (root/'selector.json').exists():counts['selector_new_maps']=audit_selector(root)
    verify(root)
    save_csv(root/'audit.csv',details)
    (root/'audit_summary.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    print('AUDIT PASS',counts)

