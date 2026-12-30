"""Reproduce test aggregates and paired comparisons, using only the Python stdlib."""
import csv, sys, gzip, json
from pathlib import Path
from statistics import mean, stdev

def rows(p):
    with open(p, encoding="utf8") as f:
        return list(csv.DictReader(f))


def report(root):
    test, rounds = rows(root/'test.csv'), rows(root/'rounds.csv')
    print("group seed task   success  mean_cost  <=30   ball_first   ball_ever")
    by = {}
    for group in 'ABFCD':
        for kind in ['plain', 'blocked', 'side']:
            avgs = []
            for seed in (['0'] if group in 'AD' else ['7','17','27']):
                sub = [r for r in test if (r['group'],r['kind'],r['seed_run']) == (group,kind,seed)]
                by[group,kind,seed] = {r['seed']:int(r['cost']) for r in sub}
                avg = [mean(int(r[k]) for r in sub) for k in ['success','cost','fast','first_ball','touches']]
                avgs.append(avg)
                print(group, seed, kind, *avg)
            print("means", *(round(mean(x),4) for x in zip(*avgs)),
                  "SD(cost)",round(stdev(x[1] for x in avgs),4) if len(avgs)>1 else '-')
    print("Paired differences on blocked maps: other minus C, C wins/ties/losses")
    for group in 'ABFD':
        diffs = []
        for seed in ('7','17','27'):
            a = by[group,'blocked','0' if group in 'AD' else seed]
            b = by['C','blocked',seed]
            ds = [a[i]-b[i] for i in b]
            print(group,seed,round(mean(ds),3),sum(d>0 for d in ds),ds.count(0),sum(d<0 for d in ds))
            diffs.append(ds)
        print("mean over training seeds per map",mean(map(mean,zip(*diffs))))
    print("initial blocked val",mean(int(r['cost']) for r in rows(root/'baseline_val.csv') if r['kind']=='blocked'))
    for group in 'FC':
        data = [r for r in rounds if r['group']==group]
        print(group,{k:sum(int(r[k]) for r in data) for k in ['steps','runs','samples','val_steps','accepted']})
        for i in range(1,6):
            part = [r for r in data if int(r['round'])==i]
            print('round',i,'candidate/kept cost',*[round(mean(float(r[k]) for r in part),3)
                                                    for k in ['blocked_cost','kept_cost']])
        failed_pairs, count = 0, 0
        for r in data:
            with gzip.open(root/(r['seed']+'_'+group+r['round']+'.jsonl.gz'),'rt') as f:
                for line in f:
                    rec = json.loads(line)
                    count += len(rec['pairs'])
                    failed_pairs += sum(t['success'] != rec['base']['success'] for t in rec['trials'])
        print('success vs failure pairs',failed_pairs,'success vs success pairs',count-failed_pairs)

if __name__ == '__main__':
    report(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))

