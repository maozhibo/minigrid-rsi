"""Separate experiment: learn how to allocate a limited branch budget.
The only state that crosses development rounds is the selector, not the network.
The three transfer arms all start from exactly the same untouched weights.
"""
import argparse, json, math, random
from pathlib import Path
from statistics import mean
import torch
from train import network, maps, collect, fit, evaluate, fingerprint, record_id
from world import reset, state, KINDS, LIMIT

ARMS=('front','ends')
SEEDS=(7,17,27)

def choose(history, explore):
    # No special treatment of the outcome of any task. Warm start, then upper
    # confidence scores. Ties resolve to front. Freeze by empirical mean only.
    scores={}
    for a in ARMS:
        vals=[h['reward'] for h in history if h['arm']==a]
        if not vals:
            if explore:return a,{}
            continue
        bonus=.10*math.sqrt(math.log(len(history))/len(vals)) if explore else 0.
        scores[a]=mean(vals)+bonus
    return (max(scores,key=scores.get) if scores else 'front'),scores

def extra_maps(split):
    seen={state(reset(*t)) for ts in split.values() for t in ts}
    seen.update(state(reset(k,i)) for k in KINDS for i in range(20))
    def draw(k,start,n):
        result=[]
        for i in range(start,start+50000):
            s=state(reset(k,i))
            if s in seen:continue
            seen.add(s)
            result.append((k,i))
            if len(result)==n:return result
        raise RuntimeError("layout pool exhausted")
    batch=[item for pair in zip(draw('plain',70000,20),draw('blocked',75000,20)) for item in pair]
    test=[item for i,k in enumerate(KINDS) for item in draw(k,80000+5000*i,100)]
    return batch,test

def trial(model,seed,step,arm,batch):
    data=[collect(t,None,random.Random(seed*100000+t[1]),late=arm=='ends') for t in batch]
    pairs=[p for r in data for p in r['pairs']]
    cand,loss=fit(model,pairs,100,seed*100+step)
    acts=[len(run['actions']) for d in data for run in [d['base'],*d['trials']]]
    return cand,dict(arm=arm,attempts=len(acts),actions=sum(acts),pairs=len(pairs),
                     pool=record_id(pairs),weights=fingerprint(cand),loss=loss)

def experiment():
    split=maps()
    base=mean(r['cost'] for r in evaluate(split['val']))
    # Freeze every selector before constructing the transfer data.
    logs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        init=network()
        hist=[]
        for t in range(1,6):
            arm,index=choose(hist,True)
            model,info=trial(init,seed,t,arm,split['train'][40*(t-1):40*t])
            val=evaluate(split['val'],model)
            cost=mean(r['cost'] for r in val)
            hist.append(dict(**info,round=t,index=index,val_cost=cost,val_id=record_id(val),
                             reward=(base-cost)/LIMIT))
        selected,means=choose(hist,False)
        logs.append(dict(seed=seed,init_id=fingerprint(init),history=hist,
                         selected=selected,means=means))
    train,test=extra_maps(split)
    for log in logs:
        seed=log['seed']
        torch.manual_seed(seed)
        init=network()
        arms={}
        for name in ('initial','fixed_ends','learned'):
            rule=dict(initial='front',fixed_ends='ends',learned=log['selected'])[name]
            model,rec=trial(init,seed,6,rule,train)
            rows=evaluate(test,model)
            rec['scores']={k:dict(cost=mean(r['cost'] for r in rows if r['kind']==k),
                                  success=mean(r['success'] for r in rows if r['kind']==k)) for k in KINDS}
            rec['test_rows']=rows
            arms[name]=rec
        log['transfer']=arms
    return json.loads(json.dumps(dict(baseline=base,training=train,test=test,logs=logs)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=Path('results'))
    root=p.parse_args().root
    path=root/'selector.json'
    if path.exists():raise SystemExit('Choose a new folder; selector.json already exists')
    root.mkdir(parents=True,exist_ok=True)
    obj=experiment()
    path.write_text(json.dumps(obj,separators=(',',':')),encoding='utf8')
    for log in obj['logs']:
        print(log['seed'],[h['arm'] for h in log['history']],log['selected'],
              {a:v['scores']['blocked'] for a,v in log['transfer'].items()})

