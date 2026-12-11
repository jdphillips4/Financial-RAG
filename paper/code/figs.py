import os
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
RES=os.path.join(ROOT,'evaluation','results')+'/'; PRICES=os.path.join(ROOT,'evaluation','prices.json')
PAPER=os.path.join(ROOT,'paper')+'/'
import json, math, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'serif','font.size':7.5,'axes.linewidth':0.6,
  'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':0.6,'ytick.major.width':0.6,'legend.frameon':False})
D=RES; F=PAPER+'figs/'
P=json.load(open(PRICES))
rows=[json.loads(l) for l in open(D+'scored.jsonl')]
rows=[r for r in rows if not r.get('error') and r.get('correct') is not None]
by=collections.defaultdict(list)
for r in rows: by[(r['model'].split(':')[0],r['mode'])].append(r)
C={'ca':'#0072B2','cr':'#56B4E9','wd':'#999999','wa':'#E69F00','au':'#D55E00'}
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def outcome(r):
    if r['should_abstain']: return 'cr' if r['correct'] else 'au'
    if r['correct']: return 'ca'
    return 'wd' if r.get('false_abstain') else 'wa'
def cost(r):
    pr=P[r['model'].split(':',1)[1]]; pt=r.get('prompt_tokens') or 0; tt=r.get('total_tokens') or 0
    return (pt*pr['input_per_1m']+max(tt-pt,0)*pr['output_per_1m'])/1e6

# ---------- Fig 1 outcomes ----------
names={'direct':'LLM only','hybrid_fy':'RAG','rag_verified':'RAG + verifier','agent_nocritic':'Agent, no critic','agent':'Agent + critic','oracle':'Gold evidence'}
panels=[('gemini','Gemini 3.8 Flash',['direct','hybrid_fy','rag_verified','agent_nocritic','agent','oracle']),
        ('openai','OpenAI gpt-6-luna',['direct','hybrid_fy','rag_verified','agent_nocritic','agent','oracle']),
        ('ollama','Qwen3 4B (local)',['direct','hybrid_fy','rag_verified','oracle'])]
fig,axs=plt.subplots(1,3,figsize=(7.1,2.35),sharex=True,gridspec_kw={'wspace':0.08})
for ax,(m,t,modes) in zip(axs,panels):
    allm=['direct','hybrid_fy','rag_verified','agent_nocritic','agent','oracle']
    for mo in modes:
        i=allm.index(mo)
        c=collections.Counter(outcome(r) for r in by[(m,mo)]); n=len(by[(m,mo)]); left=0
        for k in ['ca','cr','wd','wa','au']:
            w=c.get(k,0)/n*100
            ax.barh(i,w,left=left,color=C[k],edgecolor='white',linewidth=0.5,height=0.72)
            if w>=7: ax.text(left+w/2,i,str(c[k]),ha='center',va='center',fontsize=6.5,color='white' if k in('ca','au') else 'black')
            left+=w
    ax.set_yticks(range(6)); ax.set_yticklabels([names[x] for x in allm] if ax is axs[0] else ['']*6)
    ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_title(t,fontsize=7.5,fontweight='bold'); ax.set_xlabel('% of 50 questions (gold evidence: 46)',fontsize=6.5)
    ax.tick_params(length=2)
import matplotlib.patches as mp
lab=['Correct answer','Correct refusal','Wrongly declined','Wrong answer','Answered unanswerable']
fig.legend(handles=[mp.Patch(color=C[k],label=l) for k,l in zip(['ca','cr','wd','wa','au'],lab)],loc='lower center',ncol=5,fontsize=6.8,bbox_to_anchor=(0.5,-0.17),handlelength=1,columnspacing=1.2)
fig.savefig(F+'fig_outcomes.pdf',bbox_inches='tight'); plt.close(fig)

# ---------- Fig 2 evidence (answerable only) ----------
fig,ax=plt.subplots(figsize=(3.4,2.3))
ms=[('gemini','Gemini'),('openai','OpenAI'),('ollama','Qwen3 4B')]
cols=[('direct','LLM only','#999999'),('hybrid_fy','RAG (retrieved)','#0072B2'),('oracle','Gold evidence','#1b2a49')]
w=0.26
for j,(mo,lab_,col) in enumerate(cols):
    for i,(m,_) in enumerate(ms):
        g=[r for r in by[(m,mo)] if not r['should_abstain']]; k=sum(r['correct'] for r in g); n=len(g); lo,hi=wilson(k,n); p=k/n*100
        x=i+(j-1)*w
        ax.bar(x,p,w*0.92,color=col,label=lab_ if i==0 else None)
        ax.errorbar(x,p,yerr=[[max(0,p-lo*100)],[max(0,hi*100-p)]],color='black',linewidth=0.6,capsize=1.5)
        ax.text(x,min(hi*100+2,101),f'{k}/{n}',ha='center',fontsize=5.6,rotation=90,va='bottom')
ax.set_xticks(range(3)); ax.set_xticklabels([x[1] for x in ms]); ax.set_ylabel('Answerable questions\nanswered correctly (%)'); ax.set_ylim(0,125); ax.set_yticks([0,25,50,75,100])
ax.legend(fontsize=6.3,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.05),handlelength=0.9,columnspacing=0.8)
fig.savefig(F+'fig_evidence.pdf',bbox_inches='tight'); plt.close(fig)

# ---------- Fig 3 retrieval hit@k ----------
R=[json.loads(l) for l in open(D+'retrieval_eval.jsonl')]
ks=[1,3,5,10,20]
fig,ax=plt.subplots(figsize=(3.4,2.2))
for mo,lab_,col,mk in [('hybrid_fy','Hybrid + company/year boost','#0072B2','o'),('hybrid','Hybrid, no boost','#E69F00','s'),('vector','Vector only','#009E73','^'),('bm25','BM25 only','#999999','x')]:
    g=[r for r in R if r['mode']==mo]; ys=[sum(r[f'hit@{k}'] for r in g)/len(g)*100 for k in ks]
    ax.plot(ks,ys,marker=mk,color=col,label=lab_,linewidth=1,markersize=3.5)
ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
ax.set_xlabel('k (passages retrieved)'); ax.set_ylabel('Gold passage in top-k (%)'); ax.set_ylim(0,60); ax.legend(fontsize=6.3,loc='upper left')
fig.savefig(F+'fig_retrieval.pdf',bbox_inches='tight'); plt.close(fig)

# ---------- Fig 4 cost vs correct ----------
fig,ax=plt.subplots(figsize=(3.4,2.4))
mk={'gemini':'o','openai':'s'}; col={'gemini':'#0072B2','openai':'#D55E00'}
short={'direct':'LLM only','hybrid_fy':'RAG','rag_verified':'RAG+ver.','agent_nocritic':'Agent','agent':'Agent+critic'}
off={('gemini','direct'):(4,-9),('gemini','hybrid_fy'):(4,4),('gemini','rag_verified'):(-6,-10),('gemini','agent_nocritic'):(4,4),('gemini','agent'):(4,-9),
     ('openai','direct'):(4,4),('openai','hybrid_fy'):(-6,-11),('openai','rag_verified'):(4,-10),('openai','agent_nocritic'):(-12,5),('openai','agent'):(5,-9)}
for m in ['gemini','openai']:
    for mo in short:
        g=by[(m,mo)]; c=sum(cost(r) for r in g)/len(g)*50; k=sum(1 for r in g if not r['should_abstain'] and r['correct'])
        ax.scatter(c,k,marker=mk[m],color=col[m],s=18,zorder=3)
        ax.annotate(short[mo],(c,k),xytext=off[(m,mo)],textcoords='offset points',fontsize=5.8)
ax.set_xscale('log'); ax.set_xticks([0.01,0.03,0.1,0.3]); ax.set_xticklabels(['$0.01','$0.03','$0.10','$0.30']); ax.minorticks_off(); ax.set_xlabel('Estimated cost for 50 questions (log scale)'); ax.set_ylabel('Answerable questions\nanswered correctly (of 40)'); ax.set_ylim(0,36)
ax.scatter([],[],marker='o',color=col['gemini'],s=18,label='Gemini'); ax.scatter([],[],marker='s',color=col['openai'],s=18,label='OpenAI'); ax.legend(fontsize=6.3,loc='lower right')
fig.savefig(F+'fig_cost.pdf',bbox_inches='tight'); plt.close(fig)

# ---------- Fig 5 perturbation ----------
g=json.load(open(D+'verifier_test_oracle.json'))['summary']; h=json.load(open(D+'verifier_test_hybrid_fy.json'))['summary']
keys=[('number_changed','Wrong\nnumber'),('wrong_metric','Wrong\nmetric'),('scale_error','Wrong\nscale'),('wrong_year','Wrong\nyear')]
fig,ax=plt.subplots(figsize=(3.4,2.2)); w=0.36
for j,(S,lab_,col) in enumerate([(g,'Gold evidence','#1b2a49'),(h,'Retrieved evidence','#0072B2')]):
    for i,(k,_) in enumerate(keys):
        n=S[k]['n']; p=S[k]['detection_rate']; kk=round(p*n); lo,hi=wilson(kk,n); x=i+(j-0.5)*w
        ax.bar(x,p*100,w*0.92,color=col,label=lab_ if i==0 else None)
        ax.errorbar(x,p*100,yerr=[[max(0,p*100-lo*100)],[max(0,min(hi*100,100)-p*100)]],color='black',linewidth=0.6,capsize=1.5)
ax.set_xticks(range(4)); ax.set_xticklabels([x[1] for x in keys]); ax.set_ylabel('Injected errors flagged (%)'); ax.set_ylim(0,118); ax.set_yticks([0,25,50,75,100])
ax.legend(fontsize=6.3,loc='upper center',ncol=2,bbox_to_anchor=(0.5,1.04))
fig.savefig(F+'fig_perturb.pdf',bbox_inches='tight'); plt.close(fig)

# ---------- Fig 6 architecture ----------
fig,ax=plt.subplots(figsize=(7.1,2.9)); ax.set_xlim(0,100); ax.set_ylim(0,42); ax.axis('off')
W,H=16.4,9.8
def box(x,y,t1,t2,llm=False):
    ax.add_patch(FancyBboxPatch((x-W/2,y-H/2),W,H,boxstyle='round,pad=0.02,rounding_size=1.2',fc='#dbe9f6' if llm else 'white',ec='#0072B2' if llm else '#333333',lw=1.3 if llm else 0.8))
    ax.text(x,y+2.0,t1,ha='center',va='center',fontsize=6.3,fontweight='bold'); ax.text(x,y-1.7,t2,ha='center',va='center',fontsize=5.7,linespacing=1.15,color='#333333')
def arr(p,q): ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=7,lw=0.8,color='#333333',shrinkA=0,shrinkB=0))
xs=[9.5,29.5,49.5,69.5,89.5]; y1,y2,y3=33,18.5,5
box(xs[0],y1,'Question','plus session\nhistory'); box(xs[1],y1,'Guardrails','injection, advice,\nuncovered company'); box(xs[2],y1,'Session memory','fills in company\nand fiscal year')
box(xs[3],y1,'Planner (LLM)','JSON plan of up to\n5 tool steps',True); box(xs[4],y1,'Executor','search, tables,\ncalculator (8 calls)')
box(xs[4],y2,'Answerer (LLM)','answer citing\nevidence passages',True); box(xs[3],y2,'Citation check','one repair call,\nthen abstain'); box(xs[2],y2,'Critic','code checks figures,\nLLM checks reasons',True)
for i in range(4): arr((xs[i]+W/2,y1),(xs[i+1]-W/2,y1))
arr((xs[4],y1-H/2),(xs[4],y2+H/2)); arr((xs[4]-W/2,y2),(xs[3]+W/2,y2)); arr((xs[3]-W/2,y2),(xs[2]+W/2,y2))
dx,dy=xs[1]+2,y2; ax.add_patch(Polygon([(dx-8.5,dy),(dx,dy+5.4),(dx+8.5,dy),(dx,dy-5.4)],closed=True,fc='white',ec='#333333',lw=0.8))
ax.text(dx,dy+1.0,'All claims',ha='center',va='center',fontsize=5.9); ax.text(dx,dy-1.6,'supported?',ha='center',va='center',fontsize=5.9)
arr((xs[2]-W/2,y2),(dx+8.5,dy))
box(xs[0],y2,'Final answer','citations + tool log;\nmemory updated'); arr((dx-8.5,dy),(xs[0]+W/2,y2)); ax.text((dx-8.5+xs[0]+W/2)/2,dy+1.4,'yes',fontsize=5.9,ha='center')
box(xs[1]+2,y3,'Replan or abstain','failed claims go\nback to the planner'); arr((dx,dy-5.4),(dx,y3+H/2)); ax.text(dx+1,dy-8.0,'no',fontsize=5.9)
ax.plot([dx+W/2,99.3],[y3,y3],color='#333333',lw=0.8); ax.plot([99.3,99.3],[y3,y1+H/2+2.6],color='#333333',lw=0.8)
ax.plot([99.3,xs[3]],[y1+H/2+2.6,y1+H/2+2.6],color='#333333',lw=0.8); arr((xs[3],y1+H/2+2.6),(xs[3],y1+H/2))
ax.text(66,y3+1.3,'up to 2 replans, then the code abstains',fontsize=5.9,ha='center',style='italic')
ax.add_patch(FancyBboxPatch((50,0.6),2.2,1.5,boxstyle='round,pad=0.01',fc='#dbe9f6',ec='#0072B2',lw=1.0)); ax.text(53,1.35,'language-model call',fontsize=5.9,va='center')
ax.add_patch(FancyBboxPatch((75,0.6),2.2,1.5,boxstyle='round,pad=0.01',fc='white',ec='#333333',lw=0.8)); ax.text(78,1.35,'plain code',fontsize=5.9,va='center')
fig.savefig(F+'fig_arch.pdf',bbox_inches='tight'); plt.close(fig)
print('ok')
