"""Offline round-by-round inspector. Reads completed, audited records. Standard library only."""
import csv, json, sys, gzip
from pathlib import Path
from html import escape
from statistics import mean
from analyze import rows
def need(ok,msg):
    if not ok:raise ValueError(msg)
def doc(root):
    checks=rows(root/'audit.csv')
    log=rows(root/'rounds.csv')
    line=json.loads((root/'lineage.json').read_text())
    need(len(checks)==len(line)==len(log)==30,'expected 30 rounds')
    reason=dict(lower_cost='代价下降',higher_cost='代价上升',tie='持平',success_up='成功率提高',
                success_down='成功率下降',plain_regression='普通图退化',no_data='无新偏好')
    out=['''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MiniGrid · 逐轮核验记录</title>
<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#182e42;margin:28px auto;max-width:1050px;padding:0 22px}h1{font-size:28px}h2{font-size:21px;margin:30px 0 8px}p{max-width:850px}a,.yes{color:#046755}a{margin-right:1.2em}.no{color:#993816}small{color:#526275}table{font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:15px;width:100%;white-space:nowrap}th{background:#ebf1f6}td,th{text-align:center;padding:7px 9px;border-bottom:1px solid #dbe4e7}div{overflow-x:auto}summary{cursor:pointer;padding:8px 2px;font-weight:600}code{word-break:break-all;font-size:13px}details{background:#f6f9fa;margin:5px 0;padding:0 14px}section{border-top:1px solid #cfdae1;margin:30px 0}nav{margin-bottom:18px}</style>
<body><small>MINIGRID　/　实验记录</small><h1>谁采集经验，哪个版本进入下一轮？</h1>
<p>先看种子 7 的第 2 轮。C 组用上一轮选出的 V1 采样，F 组仍用 V0。再看种子 27 的第 4 轮，C 组拒绝候选，下一轮继续用 V3。V0 表示初始网络，Vt 表示第 t 轮候选，同一编号在不同组中可以对应不同权重。</p>
<nav><a href="#s7">种子 7</a><a href="#s17">种子 17</a><a href="#s27">种子 27</a><a href="#selector">选样试验</a></nav>
''',f'''<p>表中步数为清障验证集均值。选版同时检查普通图退化、两类成功率及总代价。展开每轮明细可比对权重标识、原始分支与完整决策依据。此页展示生成时的记录。要重新核验，请在仓库运行 <code>python audit.py &quot;{escape(str(root))}&quot; --selector</code>。</p>''']
    for seed in (7,17,27):
        out.append(f'<section id="s{seed}"><h2>训练种子 {seed}</h2>')
        for g in ('C','F'):
            title='闭环采样' if g=='C' else '固定采样'
            out.append(f'<h3>{g}　{title}</h3><div><table><tr><th>轮次</th><th>父版</th><th>采样</th><th>新增偏好</th><th>父版步数</th><th>候选步数</th><th>判定</th><th>保留</th><th>下轮采样</th></tr>')
            tabs=[]
            prev=None
            for t in range(1,6):
                i=(seed//10)*10+(5 if g=='C' else 0)+t-1
                a,r,l=checks[i],log[i],line[i]
                tag=f'{seed}_{g}{t}'
                need((l['seed'],l['group'],l['round'])==(seed,g,t),tag)
                for key in ('parent','sampler','chosen','round','group','seed'):need(a[key]==r[key],tag+key)
                for key in ('sampler_id','chosen_id','candidate_id','parent_id','trajectory_id','pool_id'):
                    need(a[key]==l[key],tag+key)
                if prev is None:initial=a['parent_id']
                else:need(a['parent_id']==prev,tag+' parent')
                need(a['sampler_id']==(a['parent_id'] if g=='C' else initial),tag+' collector')
                prev=a['chosen_id']
                need(prev==a['candidate_id' if l['accepted'] else 'parent_id'],tag+' selection')
                if t<5:need(line[i+1]['sampler_id']==(prev if g=='C' else initial),tag+' next')
                accepted=l['accepted']
                action=('接受' if accepted else '拒绝')+' · '+reason[a['reason']]
                nextv='结束' if t==5 else 'V'+a['next_sampler']
                out.append(f"""<tr><td>{t}</td><td>V{a['parent']}</td><td>V{a['sampler']}</td><td>{r['samples']}</td><td>{float(a['old_cost']):.2f}</td><td>{float(a['new_cost']):.2f}</td><td class="{'yes' if accepted else 'no'}">{action}</td><td>V{a['chosen']}</td><td>{nextv}</td></tr>""")
                with gzip.open(root/(tag+'.jsonl.gz'),'rt',encoding='utf8') as f:
                    case=json.loads(list(f)[1])
                b=case['base']
                evidence=''.join(f"<tr><td>{x['at']+1}</td><td>{escape(b['log'][x['at']]['name'])}</td><td>{escape(b['log'][x['at']]['candidates'][x['alt']][2])}</td><td>{b['cost']}</td><td>{x['cost']}</td><td>{['平局','替换更好','原选择更好'][x['sign']]}</td></tr>" for x in case['trials'])
                ids=''.join(f'<p>{label}　<code>{escape(a[k])}</code></p>' for k,label in [('parent_id','父版'),('sampler_id','采样'),('candidate_id','候选'),('chosen_id','保留'),('pool_id','偏好池')])
                val=''.join(f"<tr><td>{q}</td><td>{l[k]['plain_success']:.1%}</td><td>{l[k]['blocked_success']:.1%}</td><td>{l[k]['plain_cost']:.2f}</td><td>{l[k]['blocked_cost']:.2f}</td></tr>" for k,q in [('old','父版'),('new','候选')])
                tabs.append(f"""<details><summary>第 {t} 轮 · {action}　采样标识 {a['sampler_id'][:10]} → 保留标识 {prev[:10]}</summary>
                <p>训练地图 {b['task'][1]}，记录文件 {tag}.jsonl.gz 第 2 行。决策序号从 1 开始。ball 表示拾球，key 表示拿钥匙，drop 表示放置；两次 drop 可以选择不同位置。</p>
                <div><table><tr><th>决策</th><th>原选择</th><th>替换</th><th>原代价</th><th>分支代价</th><th>反馈</th></tr>{evidence}</table></div>
                <p>累计 {l['total_pairs']} 对偏好。父版到候选的参数变化量（L2）为 {float(a['delta_l2']):.4f}。版本选择使用下列指标。</p>
                <div><table><tr><th>版本</th><th>普通成功率</th><th>清障成功率</th><th>普通代价</th><th>清障代价</th></tr>{val}</table></div>{ids}</details>""")
            out.extend(['</table></div>',*tabs])
        out.append('</section>')
    sel=json.loads((root/'selector.json').read_text())
    out.append('<section id="selector"><h2>独立选样试验</h2><p>每轮只保留选样器统计量，技能网络重新初始化为同一份权重。前两轮各试一种规则，之后按平均反馈与探索加分选择。最终依据历史平均反馈冻结选样规则，用相同新地图重新训练和测试。</p>')
    label={'front':'从头','ends':'首尾交替'}
    for s in sel['logs']:
        out.append(f"<h3>种子 {s['seed']}　最终选择{label[s['selected']]}</h3><div><table><tr><th>轮次</th><th>选择</th><th>从头指数</th><th>首尾指数</th><th>验证代价</th><th>反馈</th></tr>")
        for h in s['history']:
            x,y=[f"{h['index'][k]:.4f}" if k in h['index'] else '探索' for k in label]
            out.append(f"<tr><td>{h['round']}</td><td>{label[h['arm']]}</td><td>{x}</td><td>{y}</td><td>{h['val_cost']:.2f}</td><td>{h['reward']:+.4f}</td></tr>")
        out.append('</table></div>')
    out.append('<h3>新清障地图平均步数</h3>')
    for name,k in [('固定从头','initial'),('固定首尾交替','fixed_ends'),('自适应','learned')]:
        cost=mean(q['transfer'][k]['scores']['blocked']['cost'] for q in sel['logs'])
        out.append(f'<p>{name}　<b>{cost:.2f}</b> 步</p>')
    out.append('<p>自适应方案选择的是预设规则。其效果需要和两种固定选择同时比较，不能从优于其中一个对照推出改进方法持续变强。</p></section></body></html>')
    return ''.join(out)
if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
    (p/'trace.html').write_text(doc(p),encoding='utf8')
    print('Saved',p/'trace.html')

