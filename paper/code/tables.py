import os
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
RES=os.path.join(ROOT,'evaluation','results')+'/'; PRICES=os.path.join(ROOT,'evaluation','prices.json')
PAPER=os.path.join(ROOT,'paper')+'/'
import json, math, collections
D=RES; O=PAPER
P=json.load(open(PRICES))
S=[json.loads(l) for l in open(D+'scored.jsonl')]
S=[r for r in S if not r.get('error') and r.get('correct') is not None]
by=collections.defaultdict(list)
for r in S: by[(r['model'].split(':')[0],r['mode'])].append(r)
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def st(r):
    if r['should_abstain']: return 'cr' if r['correct'] else 'au'
    if r['correct']: return 'ca'
    return 'wd' if r.get('false_abstain') else 'wa'
def cost(r):
    pr=P[r['model'].split(':',1)[1]]; pt=r.get('prompt_tokens') or 0; tt=r.get('total_tokens') or 0
    return (pt*pr['input_per_1m']+max(tt-pt,0)*pr['output_per_1m'])/1e6
names={'direct':'LLM only','hybrid_fy':'RAG','rag_calc':'RAG + calculator','rag_verified':'RAG + verifier','agent_nocritic':'Agent, no critic','agent':'Agent + critic','oracle':'Gold evidence$^\\dagger$'}
models=[('gemini','Gemini 3.8 Flash'),('openai','OpenAI gpt-6-luna'),('ollama','Qwen3 4B-instruct (local)')]
lines=[]
for mi,(m,mn) in enumerate(models):
    lines.append('\\multicolumn{7}{l}{\\textit{%s}}\\\\'%mn)
    for mo in ['direct','hybrid_fy','rag_calc','rag_verified','agent_nocritic','agent','oracle']:
        g=by.get((m,mo));
        if not g: continue
        c=collections.Counter(st(r) for r in g); n=len(g); acc=sum(r['correct'] for r in g); lo,hi=wilson(acc,n)
        nans=sum(1 for r in g if not r['should_abstain'])
        lines.append('\\quad %s & %d/%d & %d & %d & %d/10 & %.0f & [%.0f, %.0f]\\\\'%(names[mo],c['ca'],nans,c['wa'],c['wd'],c['au'],acc/n*100,lo*100,hi*100))
    if mi<2: lines.append('\\addlinespace')
open(O+'tab_main.tex','w').write('\n'.join(lines))
# cost table
L=[]
for mi,(m,mn) in enumerate(models):
    L.append('\\multicolumn{6}{l}{\\textit{%s}}\\\\'%mn)
    for mo in ['direct','hybrid_fy','rag_verified','agent_nocritic','agent']:
        g=by.get((m,mo));
        if not g: continue
        k=sum(1 for r in g if not r['should_abstain'] and r['correct'])
        ms=sorted(r['total_ms']/1000 for r in g); p95=ms[math.ceil(0.95*len(ms))-1]; mean=sum(ms)/len(ms)
        if m=='ollama': cs,cpc='0','--'
        else:
            tot=sum(cost(r) for r in g); cs='%.3f'%tot; cpc=('%.4f'%(tot/k)) if k else '--'
        L.append('\\quad %s & %d & \\$%s & %s & %.1f & %.0f\\\\'%(names[mo],k,cs.replace('0',' 0',0) if False else cs,('\\$'+cpc) if cpc!='--' else '--',mean,p95))
    if mi<2: L.append('\\addlinespace')
open(O+'tab_cost.tex','w').write('\n'.join(L))
print(open(O+'tab_main.tex').read()); print(open(O+'tab_cost.tex').read())
tot={m:sum(cost(r) for r in S if r['model'].startswith(m)) for m,_ in models}
print(tot)
