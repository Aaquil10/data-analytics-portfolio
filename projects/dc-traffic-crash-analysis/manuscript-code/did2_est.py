import pandas as pd, numpy as np, pickle, warnings, re; warnings.filterwarnings('ignore')
import pyfixest as pf
from scipy import stats
from sklearn.neighbors import NearestNeighbors
d=pickle.load(open('did2_panels.pkl','rb')); s=d['sites'].copy(); cells=d['cells']; NM=d['NM']
s['ward']=s.ward.map(lambda v: f'Ward {int(v)}' if pd.notna(v) else None)
OUT=['all','inj','spd','vru','ksi']
def feats(p): 
    return np.c_[np.log1p(p['all'][:,36:84].sum(1)),np.log1p(p['inj'][:,36:84].sum(1)),np.log1p(p['all'][:,0:36].sum(1))]
def match(rad,k=3,cal=1.0,notyet=False):
    ps,pc=d['res'][rad]
    cT={o:np.cumsum(np.c_[np.zeros(len(ps[o])),ps[o]],axis=1) for o in ['all','inj']}; cC={o:np.cumsum(np.c_[np.zeros(len(pc[o])),pc[o]],axis=1) for o in ['all','inj']}
    a=s.smi.values
    def F(cum,rows,aa):
        return np.c_[np.log1p(cum['all'][rows,aa]-cum['all'][rows,aa-24]),np.log1p(cum['inj'][rows,aa]-cum['inj'][rows,aa-24]),np.log1p(cum['all'][rows,aa-24]-cum['all'][rows,aa-48]),np.log1p(cum['all'][rows,aa-48]-cum['all'][rows,aa-72])]
    fT=F(cT,np.arange(len(s)),a); sd=np.r_[fT].std(0)
    chosen={}
    allC=np.arange(len(pc['all']))
    for i in range(len(s)):
        fc=F(cC,allC,np.full(len(allC),a[i])); dd=np.sqrt((((fc-fT[i])/sd)**2).sum(1)); o=np.argsort(dd)[:k]
        o=[j for j in o if dd[j]<=cal*2]
        if o: chosen[i]=list(o)
    return ps,pc,chosen,fT,None,sd
def smd(a,b): return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)
def stack(rad,k=3,pre=36,post=12,sites=None,outcomes=OUT):
    ps,pc,chosen,fT,fC,sd=match(rad,k)
    rows=[]
    for i,pick in chosen.items():
        a=int(s.smi.iat[i]); months=np.arange(max(0,a-pre),min(NM-1,a+post-1)+1)
        for u,(kind,idx) in enumerate([('T',i)]+[('C',p) for p in pick]):
            src=ps if kind=='T' else pc
            df=pd.DataFrame({'set':i,'unit':f'{i}_{u}','treated':int(kind=='T'),'mi':months,'rel':months-a,'type':s.type.iat[i]})
            for o in outcomes: df[o]=src[o][idx,months]
            rows.append(df)
    df=pd.concat(rows,ignore_index=True); df['setmonth']=df.set.astype(str)+'_'+df.mi.astype(str)
    df['tp']=df.treated*(df.rel>=0).astype(int)
    return df,chosen,ps,pc,fT,fC
def did(df,o,vcov='set'):
    m=pf.fepois(f'{o} ~ tp | unit + setmonth',data=df,vcov={'CRV1':vcov}); co=m.coef()['tp'];se=m.se()['tp']
    return dict(pct=(np.exp(co)-1)*100,lo=(np.exp(co-1.96*se)-1)*100,hi=(np.exp(co+1.96*se)-1)*100,p=m.pvalue()['tp'])
def pretest(m,pre_only=True):
    names=[n for n in m.coef().index if int(re.findall(r'-?\d+',n)[-1])<-1]; idx=[list(m.coef().index).index(n) for n in names]
    b=m.coef().values[idx]; V=m._vcov[np.ix_(idx,idx)]; chi=float(b@np.linalg.pinv(V)@b); return chi,len(b),1-stats.chi2.cdf(chi,len(b))
R={}
for rad in [100,250]:
    df,chosen,ps,pc,fT,fC=stack(rad)
    ti=list(chosen); cj=[p for v in chosen.values() for p in v]
    bal={'n_sites_matched':len(chosen),'n_unique_controls':len(set(cj)),
         'T_all':np.mean([ps['all'][i,s.smi.iat[i]-24:s.smi.iat[i]].sum() for i in ti]),'C_all':np.mean([pc['all'][p,s.smi.iat[i]-24:s.smi.iat[i]].sum() for i,v in chosen.items() for p in v]),
         'T_inj':np.mean([ps['inj'][i,s.smi.iat[i]-24:s.smi.iat[i]].sum() for i in ti]),'C_inj':np.mean([pc['inj'][p,s.smi.iat[i]-24:s.smi.iat[i]].sum() for i,v in chosen.items() for p in v]),
         'smd_all':0,'smd_inj':0,
         'smd_all_unmatched':smd(ps['all'][:,36:84].sum(1),pc['all'][:,36:84].sum(1))}
    print(rad,'balance',{k:round(float(v),2) for k,v in bal.items()})
    r={'bal':bal,'n_sets':len(chosen)}
    r['main']={o:did(df,o) for o in OUT}
    for o,v in r['main'].items(): print(f'  {rad}m {o}: {v["pct"]:+.1f}% [{v["lo"]:+.1f},{v["hi"]:+.1f}] p={v["p"]:.3f}')
    # ring 100-250 (spillover/displacement) using 250 panel minus 100 panel
    if rad==250:
        ps1,pc1=d['res'][100]; df1,_,_,_,_,_=stack(100)
        # ring outcome: build via merging (same match differs by radius, so rebuild with 250 matches)
        dfr=df.copy(); ring=[]
        for i,pick in chosen.items():
            a=int(s.smi.iat[i]); months=np.arange(max(0,a-36),min(NM-1,a+12-1)+1)
            for kind,idx in [('T',i)]+[('C',p) for p in pick]:
                src250,src100=(ps,ps1) if kind=='T' else (pc,pc1)
                ring.append(src250['all'][idx,months].astype(int)-src100['all'][idx,months].astype(int))
        dfr['ringall']=np.concatenate(ring); r['ring']=did(dfr,'ringall'); print('  ring 100-250 all:',{k:round(float(v),3) for k,v in r['ring'].items()})
    # event study
    d2=df[(df.rel>=-24)&(df.rel<=11)]; r['es']={}
    for o in ['all','inj']:
        m=pf.fepois(f'{o} ~ i(rel, treated, ref=-1) | unit + setmonth',data=d2,vcov={'CRV1':'set'}); t=m.tidy().reset_index(); t['rel']=t['Coefficient'].str.extract(r'(-?\d+)(?!.*\d)')[0].astype(int)
        r['es'][o]=t; r['es'][o+'_pre']=pretest(m); print(f'  ES {o} pretest chi2={r["es"][o+"_pre"][0]:.1f} df={r["es"][o+"_pre"][1]} p={r["es"][o+"_pre"][2]:.3f}')
    # by type
    r['bt']={}
    for ty in ['Speed','Red Light','Stop Sign','Truck Restriction']:
        sub=df[df.type==ty]
        if sub.set.nunique()>=5: r['bt'][ty]=dict(n=int(sub.set.nunique()),**did(sub,'all')); r['bt'][ty+'_inj']=did(sub,'inj')
    # isolated sites only (no other camera within 200 m)
    iso=set(s.index[s.nn_cam_m>=200]); sub=df[df.set.isin(iso)]; r['iso']={o:did(sub,o) for o in ['all','inj']}; r['iso']['n']=sub.set.nunique()
    print('  isolated sites n=',r['iso']['n'],{o:round(r['iso'][o]['pct'],1) for o in ['all','inj']})
    # placebo in time: pretend activation 24 months earlier; use only pre-activation months
    dp=df[df.rel<0].copy(); dp['tp']=dp.treated*(dp.rel>=-24).astype(int); dp=dp[dp.rel>=-36]
    r['plc_time']={o:did(dp,o) for o in ['all','inj']}; print('  placebo-in-time:',{o:(round(v['pct'],1),round(v['p'],2)) for o,v in r['plc_time'].items()})
    # robustness: 1:1 and 1:5 matching, 6-month post, 12-month pre-window; different outcome clustering by ward-of-site
    for kk in [1,5]:
        dk,*_=stack(rad,k=kk); r[f'k{kk}']={o:did(dk,o) for o in ['all','inj']}; print(f'  k={kk}:',{o:round(r[f"k{kk}"][o]['pct'],1) for o in ['all','inj']})
    d6=df[(df.rel<6)]; r['post6']={o:did(d6,o) for o in ['all','inj']}
    R[rad]=r
# permutation test (placebo in space), 100 m, aggregate log-ratio estimator
ps,pc=d['res'][100]; rng=np.random.default_rng(1)
cs={o:np.cumsum(np.c_[np.zeros(len(pc[o])),pc[o]],axis=1) for o in ['all','inj']}
def win(cum,rows,a,lo,hi): return (cum[rows,a+hi]-cum[rows,a+lo]) if np.ndim(a)==0 else None
def agg(panel_rows_sum_pre,panel_rows_sum_post): return np.log(panel_rows_sum_post/panel_rows_sum_pre)
def est(src_cum,rows,starts,poolcum):
    # rows: unit indices; starts: month idx; use window pre -24..-1, post 0..11
    tp=sum(src_cum[r,a+9]-src_cum[r,a] for r,a in zip(rows,starts)); tpre=sum(src_cum[r,a]-src_cum[r,a-24] for r,a in zip(rows,starts))
    return tp,tpre
spre=np.array(s.smi); 
cs_s={o:np.cumsum(np.c_[np.zeros(len(ps[o])),ps[o]],axis=1) for o in ['all','inj']}
pool_rows=np.arange(len(pc['all']))
pool_tot={}
for o in ['all','inj']:
    P=cs[o].sum(0)  # pool total by month cumul
    pool_tot[o]=P
def theta(o,tp,tpre,starts):
    Pp=sum(pool_tot[o][a+9]-pool_tot[o][a] for a in starts); Ppre=sum(pool_tot[o][a]-pool_tot[o][a-24] for a in starts)
    return np.log(tp/tpre)-np.log(Pp/Ppre)
perm={}
base=pc['all'][:,36:84].sum(1); thr=np.percentile(ps['all'][:,36:84].sum(1),25); elig=np.where(base>=thr)[0]
for o in ['all','inj']:
    tp,tpre=est(cs_s[o],range(len(s)),spre,None); obs=theta(o,tp,tpre,spre)
    sims=[]
    for b in range(500):
        rows=rng.choice(elig,len(s),replace=False); st=rng.permutation(spre)
        tp_,tpre_=est(cs[o],rows,st,None); sims.append(theta(o,tp_,tpre_,st))
    sims=np.array(sims); perm[o]=dict(obs=obs,pct=(np.exp(obs)-1)*100,p=(np.sum(np.abs(sims-sims.mean())>=abs(obs-sims.mean()))+1)/(len(sims)+1),sim_sd=sims.std(),sims=sims,n_elig=len(elig))
    print('perm',o,'obs %.3f (%.1f%%) sim mean %.3f sd %.3f p=%.3f'%(obs,perm[o]['pct'],sims.mean(),sims.std(),perm[o]['p']))
R['perm']=perm
pickle.dump(R,open('did2_results.pkl','wb'))
