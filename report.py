"""Rebuild the two results tables, the paired analysis and a training example using the standard library."""
import csv,gzip,json,sys
from pathlib import Path
from statistics import mean, stdev
from analyze import rows
def summarize(root):
    main=rows(root/'test.csv')
    tests=main+rows(root/'supplement'/'test.csv')
    log=rows(root/'rounds.csv')
    def avg(rs,k):return mean(float(r[k]) for r in rs)
    print('Group  plain_cost  blocked_cost  side_cost  blocked_success  blocked_within_30')
    for g in 'ABFCDG':
        t=[[r for r in tests if (r['group'],r['kind'])==(g,k)] for k in ['plain','blocked','side']]
        print(g,*['%.2f'%avg(rs,'cost') for rs in t],*['%.1f%%'%(100*avg(t[1],col)) for col in ['success','fast']])
    print('Seed | F cost | C cost | saved | C wins/ties/losses')
    savings=[]
    for seed in ['7','17','27']:
        f,c=[{r['seed']:int(r['cost']) for r in main if (r['seed_run'],r['kind'],r['group'])==(seed,'blocked',g)} for g in 'FC']
        assert f.keys()==c.keys() and len(f)==100
        delta=[f[k]-c[k] for k in f]
        savings.append(mean(delta))
        print(seed,mean(f.values()),mean(c.values()),mean(delta),sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta))
    print('Average saved, sample SD',mean(savings),stdev(savings))
    for g in 'FC':
        rs=[r for r in log if r['group']==g]
        print(g,'accepted/runs/actions/pairs',*[sum(int(a[k]) for a in rs) for k in ['accepted','runs','steps','samples']])
        print('Validation cost of retained versions',*[round(avg([a for a in rs if int(a['round'])==t],'kept_cost'),3) for t in range(1,6)])
    with gzip.open(root/'7_C2.jsonl.gz','rt') as file:
        r=next(r for r in map(json.loads,file) if r['base']['task']==['blocked',4020])
        print('4020 base', r['base']['cost'],'branches (decision,cost,sign)',[(t['at'],t['cost'],t['sign'])for t in r['trials']])
    print('G clear-key examples',sum(float(r['clear_key']) for r in rows(root/'supplement'/'rounds.csv')))
if __name__=='__main__':summarize(Path(sys.argv[1]) if len(sys.argv)>1 else Path('results'))
