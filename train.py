"""Run from the repository directory. No network, pretrained model or external labels."""
import argparse
import csv
import gzip
import json
import random
import hashlib
from copy import deepcopy
from statistics import mean
from pathlib import Path
import torch
from torch import nn
from world import KINDS, reset, state, run, metric

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def network():
    m = nn.Sequential(nn.Linear(18, 64), nn.ReLU(), nn.Linear(64, 64),
                      nn.ReLU(), nn.Linear(64, 1))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def predictor(m):
    @torch.no_grad()
    def score(xs):
        return m(torch.tensor(xs)).flatten().tolist()
    return score


def maps(small=False):
    # Ignore colors for uniqueness. Reserve the pilot layouts.
    seen = {state(reset(k, i)) for k in KINDS for i in range(20)}
    groups = {}
    for split, offset, n in [('train', 1000, 100), ('val', 20000, 50), ('test', 40000, 100)]:
        groups[split] = []
        for j, kind in enumerate(KINDS if split == 'test' else KINDS[:2]):
            seed = offset + 3000*j
            count = 0
            while count < (5 if small else n):
                s = state(reset(kind, seed))
                if s not in seen:
                    seen.add(s)
                    groups[split].append((kind, seed))
                    count += 1
                seed += 1
    train = groups['train']
    h = len(train)//2
    groups['train'] = [t for ab in zip(train[:h], train[h:]) for t in ab]
    return groups


def collect(task, policy, rng, late=False):
    base = run(task, policy)
    branches = []
    for i, d in enumerate(base['log']):
        ids = [k for k in range(len(d['xs'])) if k != d['j']]
        rng.shuffle(ids)
        for order, j in enumerate(ids):
            branches.append((order, i, j))
    # Cover the earliest decision first, then one alternative per subsequent decision.
    pairs, trials = [], []
    ordered = sorted(branches)
    if late and ordered:
        # Post-hoc control: alternate early and late decision points in each pass.
        ordered = []
        for rank in sorted({b[0] for b in branches}):
            pool = [b for b in branches if b[0]==rank]
            while pool:
                ordered.append(pool.pop(0))
                if pool:
                    ordered.append(pool.pop())
    for _, i, j in ordered[:7]:
        d = base['log'][i]
        prefix = base['actions'][:d['at']]
        result = run(task, policy, force=(prefix, d['s'], j,
                     [a['picked'] for a in base['log'][:i]]))
        def objective(r):
            return (r['success'], -r['cost'])
        sign = int(objective(result) > objective(base)) - int(objective(base) > objective(result))
        trials.append(dict(at=i, alt=j, sign=sign, cost=result['cost'],
                           success=result['success'], actions=result['actions']))
        if sign:
            a, b = (j, d['j']) if sign == 1 else (d['j'], j)
            pairs.append([d['xs'][a], d['xs'][b]])
    return dict(base=base, trials=trials, pairs=pairs)


def fit(model, pairs, steps, seed):
    candidate = deepcopy(model)
    if not pairs:
        return candidate, None
    opt = torch.optim.Adam(candidate.parameters(), lr=.001)
    data = torch.tensor(pairs)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        batch = data[torch.randint(len(data), (32,), generator=generator)]
        score = candidate(batch).squeeze(-1)
        # Add the same prior used at execution time.
        score = score + .6*batch[:,:,0] - .3*batch[:,:,11] - 1.2*batch[:,:,12]
        loss = nn.functional.softplus(score[:,1] - score[:,0]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return candidate, float(loss.detach())


def evaluate(tasks, m=None, expert=False):
    policy = predictor(m) if m is not None else None
    return [metric(run(t, policy, expert)) for t in tasks]


def aggregate(rows):
    return {k+'_'+col: mean(r[col] for r in rows if r['kind'] == k)
            for k in KINDS[:2] for col in ('success', 'cost', 'fast', 'first_ball')}


def accept(old, new):
    def key(v):
        return (round(v['plain_success'] + v['blocked_success'], 9),
                -round(v['plain_cost'] + v['blocked_cost'], 9))
    return round(old['plain_success']-new['plain_success'],9)<=.02 and key(new)>key(old)


def fingerprint(model):
    """Identify actual tensors, independent of checkpoint ZIP metadata."""
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        t = value.detach().cpu().contiguous()
        h.update(str((key,str(t.dtype),tuple(t.shape))).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def record_id(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                                    allow_nan=False).encode()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out, small=False):
    out.mkdir(exist_ok=False, parents=True)
    split = maps(small)
    (out/'maps.json').write_text(json.dumps(split, indent=1))
    logs, test, snapshots = [], [], []
    lineage = []
    baseline = evaluate(split['val'])
    rounds = 5
    batch_size = len(split['train'])//rounds
    for seed in ([7] if small else [7, 17, 27]):
        torch.manual_seed(seed)
        init = network()
        torch.save(init.state_dict(), out/f'{seed}_0.pt')
        # F is a control: same optimization schedule and validation as C,
        # but the collector never changes. B reuses F's exact raw data.
        for group in ['F','C']:
            current, version, history = init, 0, []
            previous = aggregate(baseline)
            for t in range(1, rounds+1):
                tasks = split['train'][(t-1)*batch_size:t*batch_size]
                collector = current if group == 'C' else init
                sampler = predictor(collector)
                before = fingerprint(current)
                records = [collect(task, sampler, random.Random(seed*100000+task[1])) for task in tasks]
                with gzip.open(out/f'{seed}_{group}{t}.jsonl.gz','wt', encoding='utf8') as f:
                    for record in records:
                        f.write(json.dumps(record, separators=(',',':'))+'\n')
                data = [p for rec in records for p in rec['pairs']]
                history.extend(data)
                candidate, loss = fit(current, history, 100, seed*100+t)
                torch.save(candidate.state_dict(), out/f'{seed}_{group}{t}.pt')
                rows = evaluate(split['val'], candidate)
                scores = aggregate(rows)
                ok = bool(data) and accept(previous, scores)
                lineage.append(dict(seed=seed,group=group,round=t,parent_id=before,
                    sampler_id=fingerprint(collector),trajectory_id=record_id(records),
                    new_pairs=len(data),total_pairs=len(history),pool_id=record_id(history),
                    fit_seed=seed*100+t,candidate_id=fingerprint(candidate),old=previous,
                    new=scores,accepted=bool(ok),chosen_id=fingerprint(candidate if ok else current)))
                log = dict(seed=seed, group=group, round=t, parent=version,
                           sampler=version if group == 'C' else 0, accepted=int(ok),
                           samples=len(data), loss=loss,
                           runs=sum(1+len(r['trials']) for r in records),
                           steps=sum(len(r['base']['actions'])+sum(len(a['actions']) for a in r['trials']) for r in records),
                           val_steps=sum(r['steps'] for r in rows), **scores)
                if ok:
                    current, version, previous = candidate, t, scores
                logs.append(dict(**log, chosen=version, kept_cost=previous['blocked_cost'],
                                 kept_success=previous['blocked_success']))
                print(seed,group,t,'pairs',len(data),'candidate',scores['blocked_cost'],
                      'kept',version,flush=True)
                save_csv(out/'rounds.csv', logs)
                snapshots.extend(dict(seed_run=seed,group=group,iteration=t,**r) for r in rows)
            torch.save(current.state_dict(), out/f'{seed}_{group}.pt')
            if group == 'F':
                single, _ = fit(init, history, 500, seed*100+20)
                torch.save(single.state_dict(), out/f'{seed}_B.pt')
    save_csv(out/'validation.csv',snapshots)
    save_csv(out/'baseline_val.csv',baseline)
    (out/'lineage.json').write_text(json.dumps(lineage,indent=2),encoding='utf8')
    # All model files are frozen before any final evaluation.
    for group in ['A','D','B','F','C']:
        for seed in ([0] if group in ['A','D'] else ([7] if small else [7,17,27])):
            model = None
            if seed:
                model = network()
                model.load_state_dict(torch.load(out/f'{seed}_{group}.pt', weights_only=True))
            rows = evaluate(split['test'], model, group == 'D')
            test.extend(dict(group=group, seed_run=seed, **r) for r in rows)
            print(group, seed, aggregate(rows),flush=True)
    save_csv(out/'test.csv',test)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    main(args.out, args.small)

