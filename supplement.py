"""Post-hoc sensitivity check. H0 collector, first/last interleaved branches."""
from train import (torch, network, evaluate, aggregate, fit, accept, collect, random,
                   save_csv, Path, json, gzip, mean, argparse)

parser = argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path('results'))
args = parser.parse_args()
root = args.root
out = root/'supplement'
out.mkdir(exist_ok=False)
split = json.loads((root/'maps.json').read_text())
initial = aggregate(evaluate(split['val']))
rounds, tests = [], []
for seed in [7,17,27]:
    torch.manual_seed(seed)
    model, prev, history, parent = network(), initial, [], 0
    for t in range(1,6):
        recs = [collect(task,None,random.Random(seed*100000+task[1]),late=True)
                for task in split['train'][(t-1)*40:t*40]]
        with gzip.open(out/f'{seed}_G{t}.jsonl.gz','wt') as f:
            for r in recs:
                f.write(json.dumps(r,separators=(',',':'))+'\n')
        data = [p for r in recs for p in r['pairs']]
        history.extend(data)
        candidate, loss = fit(model,history,100,seed*100+t)
        scores = aggregate(evaluate(split['val'],candidate))
        torch.save(candidate.state_dict(),out/f'{seed}_G{t}.pt')
        ok = accept(prev,scores)
        if ok:
            model,prev,parent = candidate,scores,t
        rounds.append(dict(seed=seed,group='G',round=t,accepted=int(ok),chosen=parent,
                           samples=len(data),runs=sum(1+len(r['trials']) for r in recs),
                           steps=sum(len(r['base']['actions'])+sum(len(a['actions']) for a in r['trials']) for r in recs),
                           clear_key=sum(p[0][0] and p[1][1] and not p[0][6] for p in data),
                           clear_ball=sum(p[0][1] and p[1][0] and not p[0][6] for p in data),
                           **scores))
        save_csv(out/'rounds.csv',rounds)
        print(seed,t,parent,prev['blocked_cost'],flush=True)
    torch.save(model.state_dict(),out/f'{seed}_G.pt')
    tests.extend(dict(seed_run=seed,group='G',**r) for r in evaluate(split['test'],model))
save_csv(out/'test.csv',tests)
for task in ['plain','blocked','side']:
    print(task,[mean(r[k] for r in tests if r['kind']==task) for k in ['success','cost','fast','first_ball']])
print('runs,steps,clear_key,clear_ball',*[sum(r[k] for r in rounds) for k in ['runs','steps','clear_key','clear_ball']])

