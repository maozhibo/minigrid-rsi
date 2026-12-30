"""Deterministic audit of both baseline and adaptive policies. No optimizable asserts."""
from pathlib import Path
from collections import Counter
import argparse, random, math, gzip, json
import torch
from analyze import rows
from train import (collect, fit, fingerprint, record_id, network, predictor,
                   maps, evaluate, aggregate, save_csv)
from world import state, reset

class AuditError(ValueError): pass
def require(ok, where):
    if not ok: raise AuditError(where)

def same(a,b,where):
    if a!=b: raise AuditError(f'{where} differs')

def same_rows(actual,expected,where):
    same(len(actual),len(expected),where+' count')
    for n,(a,b) in enumerate(zip(actual,expected)):
        for k in set(a)|set(b):
            if k not in a or k not in b or str(a[k])!=str(b[k]):
                raise AuditError(f'{where} row {n+1} column {k}: observed={a.get(k)}, expected={b.get(k)}')

def check_model(path,model):
    sd=torch.load(path,weights_only=True,map_location='cpu')
    same(set(sd),set(model.state_dict()),str(path)+' keys')
    for k,v in model.state_dict().items():
        require(v.dtype==sd[k].dtype and torch.equal(v,sd[k]),f'{path} tensor {k}')

def decision(old,new,pairs):
    # Independent of train.accept. Order by success; ties require strict cost gain.
    if not pairs:return False,'no_data'
    if old['plain_success']-new['plain_success']>.020000001:return False,'plain_regression'
    d=sum(new[k+'_success']-old[k+'_success'] for k in ('plain','blocked'))
    if abs(d)>1e-9:return d>0,'success_up' if d>0 else 'success_down'
    gap=sum(old[k+'_cost']-new[k+'_cost'] for k in ('plain','blocked'))
    return gap>1e-9,('lower_cost' if gap>1e-9 else 'tie' if abs(gap)<1e-9 else 'higher_cost')

def validate_record(rec,tag):
    b=rec['base']
    pairs=[]
    for a in rec['trials']:
        d=b['log'][a['at']]
        same(a['actions'][:d['at']],b['actions'][:d['at']],tag+' prefix')
        require(a['alt']!=d['j'],tag+' invalid branch')
        x,y=(b['success'],-b['cost']),(a['success'],-a['cost'])
        vote=(x<y)-(x>y)
        same(a['sign'],vote,tag+' feedback')
        if vote:
            ij=(a['alt'],d['j']) if vote>0 else (d['j'],a['alt'])
            pairs.append([d['xs'][j] for j in ij])
    same(rec['pairs'],pairs,tag+' preference pairs')

def audit(root,small=False):
    split=maps(small)
    same(json.loads((root/'maps.json').read_text()),json.loads(json.dumps(split)),'maps')
    tasks=[t for ts in split.values() for t in ts]
    same(len(set(state(reset(*t)) for t in tasks)),len(tasks),'overlapping layouts')
    seeds=[7] if small else [7,17,27]
    cases=len(split['train'])//5
    base=evaluate(split['val'])
    same_rows(rows(root/'baseline_val.csv'),base,'initial validation')
    lineage=json.loads((root/'lineage.json').read_text())
    same(len(lineage),len(seeds)*10,'lineage length')
    logs,vals,retained,details=[],[],{},[]
    counts=Counter()
    for seed in seeds:
        torch.manual_seed(seed)
        init=network()
        check_model(root/f'{seed}_0.pt',init)
        for group in ('F','C'):
            pool=[]
            parent,model,prev=0,init,aggregate(base)
            for t in range(1,6):
                tag=f'{seed}_{group}{t}'
                sampler=parent if group=='C' else 0
                collector=model if group=='C' else init
                batch=split['train'][(t-1)*cases:t*cases]
                raw=[collect(job,predictor(collector),random.Random(seed*100000+job[1])) for job in batch]
                with gzip.open(root/(tag+'.jsonl.gz'),'rt',encoding='utf8') as f:
                    stored=list(map(json.loads,f))
                same(len(stored),cases,tag+' task count')
                for rec,ob in zip(raw,stored):
                    where=tag+' map '+str(rec['base']['task'][1])
                    validate_record(ob,where)
                    same(ob,json.loads(json.dumps(rec)),where+' full trajectory')
                new=[p for rec in raw for p in rec['pairs']]
                pool.extend(new)
                candidate,loss=fit(model,pool,100,seed*100+t)
                check_model(root/(tag+'.pt'),candidate)
                result=evaluate(split['val'],candidate)
                vals.extend(dict(seed_run=seed,group=group,iteration=t,**v) for v in result)
                scores=aggregate(result)
                ok,why=decision(prev,scores,new)
                kept=candidate if ok else model
                chosen=t if ok else parent
                audit_line=dict(seed=seed,group=group,round=t,parent_id=fingerprint(model),
                     sampler_id=fingerprint(collector),trajectory_id=record_id(raw),
                     new_pairs=len(new),total_pairs=len(pool),pool_id=record_id(pool),
                     fit_seed=seed*100+t,candidate_id=fingerprint(candidate),old=prev,
                     new=scores,accepted=ok,chosen_id=fingerprint(kept))
                line=lineage[len(logs)]
                for name in set(audit_line)|set(line):
                    require(name in line and name in audit_line and line[name]==audit_line[name],tag+' '+name)
                actions=[len(a['actions']) for r in raw for a in [r['base'],*r['trials']]]
                counts.update(attempts=len(actions),branches=len(actions)-cases,
                              bases=cases,preferences=len(new),accepted=int(ok),validation=len(result))
                oldcost=prev['blocked_cost']
                if ok:prev=scores
                log=dict(seed=seed,group=group,round=t,parent=parent,sampler=sampler,
                       accepted=int(ok),samples=len(new),loss=loss,runs=len(actions),steps=sum(actions),
                       val_steps=sum(a['steps'] for a in result),**scores,chosen=chosen,
                       kept_cost=prev['blocked_cost'],kept_success=prev['blocked_success'])
                logs.append(log)
                details.append(dict(seed=seed,group=group,round=t,parent=parent,sampler=sampler,
                       old_cost=oldcost,new_cost=scores['blocked_cost'],reason=why,
                       chosen=chosen,next_sampler='end' if t==5 else chosen if group=='C' else 0,
                       delta_l2=math.sqrt(sum(float((v-u).double().square().sum())
                           for u,v in zip(model.parameters(),candidate.parameters()))),
                       **{k:v for k,v in audit_line.items() if k.endswith('_id')}))
                model,parent=kept,chosen
                print(tag,why,'selected',chosen,flush=True)
            check_model(root/f'{seed}_{group}.pt',model)
            retained[group,seed]=model
            if group=='F':
                single,_=fit(init,pool,500,seed*100+20)
                check_model(root/f'{seed}_B.pt',single)
                retained['B',seed]=single
    same_rows(rows(root/'rounds.csv'),logs,'rounds.csv')
    same_rows(rows(root/'validation.csv'),vals,'validation.csv')
    frozen=[]
    for group in ('A','D','B','F','C'):
        for seed in ([0] if group in ('A','D') else seeds):
            vals=evaluate(split['test'],retained.get((group,seed)),group=='D')
            frozen.extend(dict(group=group,seed_run=seed,**v) for v in vals)
    same_rows(rows(root/'test.csv'),frozen,'test.csv')
    counts.update(rounds=len(logs),test=len(frozen))
    return details,dict(counts)

def audit_selector(root):
    from selector import experiment
    actual=json.loads((root/'selector.json').read_text())
    same(actual,experiment(),'selector experiment')
    extra=actual['training']+actual['test']
    all_maps=[j for tasks in maps().values() for j in tasks]+extra
    same(len({state(reset(*t)) for t in all_maps}),940,'selector layout overlap')
    for run in actual['logs']:
        a=run['transfer']
        same(a['learned'],a['fixed_ends' if run['selected']=='ends' else 'initial'],'selector replay')
        same(len(set(m['attempts'] for m in a.values())),1,'unmatched attempt budget')
    return len(extra)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',nargs='?',type=Path,default=Path('results'))
    p.add_argument('--small',action='store_true')
    p.add_argument('--selector',action='store_true')
    a=p.parse_args()
    details,counts=audit(a.root,a.small)
    if a.selector:counts['selector_new_maps']=audit_selector(a.root)
    save_csv(a.root/'audit.csv',details)
    (a.root/'audit_summary.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    print('AUDIT PASS',counts)

