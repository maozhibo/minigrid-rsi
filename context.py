"""When does the training preference actually favor leaving the ball alone?"""
from pathlib import Path
import gzip, json, sys
from collections import Counter
from analyze import rows

root = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
stats = Counter()
for r in rows(root/'rounds.csv'):
    t, g = r['round'], r['group']
    with gzip.open(root/(r['seed']+'_'+g+t+'.jsonl.gz'),'rt') as f:
        for line in f:
            rec = json.loads(line)
            if rec['base']['task'][0] != 'blocked':
                continue
            for trial in rec['trials']:
                d = rec['base']['log'][trial['at']]
                x = d['xs'][d['j']]
                a = d['name']
                b = d['candidates'][trial['alt']][2]
                if {a,b} != {'key','ball'} or not trial['sign']:
                    continue
                winner = a if trial['sign']<0 else b
                stats[g,t,'blocked' if x[6] else 'clear',winner]+=1
print('group round | blocked: key ball | clear: key ball')
for g in 'FC':
    for t in '12345':
        print(g,t,*(stats[g,t,k,w] for k in ['blocked','clear'] for w in ['key','ball']))

