import os
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
RES=os.path.join(ROOT,'evaluation','results')+'/'; PRICES=os.path.join(ROOT,'evaluation','prices.json')
PAPER=os.path.join(ROOT,'paper')+'/'
import json, math, collections, sys
D=RES
P=json.load(open(PRICES))
rows=[json.loads(l) for l in open(D+'scored.jsonl')]
rows=[r for r in rows if not r.get('error') and r.get('correct') is not None]
def key(r): return (r['model'].split(':')[0], r['mode'])
by=collections.defaultdict(list)
for r in rows: by[key(r)].append(r)
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def outcome(r):
    if r['should_abstain']: return 'correct_refusal' if r['correct'] else 'answered_unanswerable'
    if r['correct']: return 'correct_answer'
    return 'wrongly_declined' if r.get('false_abstain') else 'wrong_answer'
def cost(r):
    m=r['model'].split(':',1)[1]; pr=P[m]
    pt=r.get('prompt_tokens') or 0; tt=r.get('total_tokens') or 0
    return (pt*pr['input_per_1m']+max(tt-pt,0)*pr['output_per_1m'])/1e6
def mcnemar_exact(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); p=sum(math.comb(n,i) for i in range(k+1))/2**n*2
    return min(1.0,p)
out={}
for k,g in by.items():
    c=collections.Counter(outcome(r) for r in g)
    n=len(g); corr=sum(r['correct'] for r in g)
    ms=sorted(r['total_ms']/1000 for r in g if r.get('total_ms') is not None)
    p95=ms[min(len(ms)-1,math.ceil(0.95*len(ms))-1)]
    out['|'.join(k)]=dict(n=n,acc=corr/n,ci=wilson(corr,n),**dict(c),cost=sum(cost(r) for r in g),
        sec=sum(ms)/len(ms),p95=p95)
json.dump(out,open(PAPER+'numbers.json','w'),indent=1)
for k,v in sorted(out.items()):
    print(k, 'n',v['n'],'acc %.3f'%v['acc'], {a:v.get(a,0) for a in ['correct_answer','correct_refusal','wrongly_declined','wrong_answer','answered_unanswerable']},'cost %.3f sec %.1f p95 %.0f'%(v['cost'],v['sec'],v['p95']))
# paired
def paired(m,a,b):
    A={r['qid']:r['correct'] for r in by[(m,a)] if not r['should_abstain']}
    B={r['qid']:r['correct'] for r in by[(m,b)] if not r['should_abstain']}
    q=set(A)&set(B); gain=sum(1 for x in q if B[x] and not A[x]); lost=sum(1 for x in q if A[x] and not B[x])
    return gain,lost,mcnemar_exact(gain,lost),len(q)
for m in ['gemini','openai']:
    print(m,'rag->nocritic',paired(m,'hybrid_fy','agent_nocritic'),'nocritic->agent',paired(m,'agent_nocritic','agent'),'rag->verified',paired(m,'hybrid_fy','rag_verified'),'direct->oracle',paired(m,'direct','oracle'))
print('qwen direct->oracle',paired('ollama','direct','oracle'))
