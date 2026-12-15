import pandas as pd,numpy as np,json,lightgbm as lgb
from scipy.stats import spearmanr
d=pd.read_pickle('crashes_clean.pkl'); d=d[(d.year>=2016)&(d.year<=2024)]
g=d.groupby(['cell','year']).agg(n=('inj','size'),inj=('inj','sum'),ksi=('ksi','sum'),vru=('vru','sum'),ped=('TOTAL_PEDESTRIANS',lambda s:(s>0).sum()),sp=('speeding','sum'),off=('OFFINTERSECTION','mean')).reset_index()
cells=g.cell.unique(); yrs=range(2016,2025)
idx=pd.MultiIndex.from_product([cells,yrs],names=['cell','year']); P=g.set_index(['cell','year']).reindex(idx).fillna(0).reset_index()
P=P.sort_values(['cell','year'])
def feats(T):
    r=P[P.year<T]; out=pd.DataFrame(index=cells)
    for k,name in [(1,'l1'),(3,'l3'),(5,'l5')]:
        s=r[r.year>=T-k].groupby('cell')[['n','inj','ksi','vru']].sum(); 
        for c in s: out[f'{c}_{name}']=s[c]
    out=out.fillna(0)
    out['first']=(r[r.n>0].groupby('cell').year.min()).reindex(cells).fillna(T)
    out['age']=T-out['first']; out['T']=T
    out['off_m']=r.groupby('cell').off.mean().reindex(cells).fillna(0)
    y=P[P.year==T].set_index('cell')[['n','inj','ksi','vru']].reindex(cells).fillna(0).add_prefix('y_')
    return pd.concat([out,y],axis=1).reset_index().rename(columns={'index':'cell'})
D=pd.concat([feats(T) for T in range(2018,2025)])
D=D[(D.n_l5>0)]   # cells with any crash in last 5 yrs
tr=D[D['T']<=2021]; te=D[D['T']>=2022]
F=[c for c in D.columns if c not in['cell','first','T'] and not c.startswith('y_')]
res={}
def cap(score,y,q):
    k=int(len(y)*q); o=np.argsort(-score,kind='stable')[:k]; return float(y[o].sum()/y.sum())
def ev(name,score,tgt='y_inj'):
    out={}
    for t in ['y_inj','y_ksi','y_vru']:
        y=te[t].values; out[t]={'top5':cap(score,y,.05),'top10':cap(score,y,.10),'rho':float(spearmanr(score,y)[0])}
    res[name]=out
ev('Last-year crash count',te.n_l1.values)
ev('5-year crash count',te.n_l5.values)
ev('5-year injury count',te.inj_l5.values)
ev('5-year KSI count',te.ksi_l5.values)
# EB-ish: shrink injury rate * crash exposure
m=tr.inj_l5.sum()/max(tr.n_l5.sum(),1)
ev('5-year EB injury rate x crashes',(te.inj_l5+20*m*0)/1+0*te.n_l5 if False else te.n_l5*((te.inj_l5+45*m)/(te.n_l5+45)))
import statsmodels.api as sm
X=sm.add_constant(np.log1p(tr[['n_l1','n_l3','n_l5','inj_l1','inj_l3','inj_l5','ksi_l5','vru_l5']]).assign(age=tr.age))
for tgt,tag in [('y_inj','inj'),('y_ksi','ksi'),('y_vru','vru')]:
    pass
mods={}
for tgt in ['y_inj','y_ksi','y_vru']:
    m1=sm.GLM(tr[tgt],X,family=sm.families.Poisson()).fit()
    Xt=sm.add_constant(np.log1p(te[['n_l1','n_l3','n_l5','inj_l1','inj_l3','inj_l5','ksi_l5','vru_l5']]).assign(age=te.age),has_constant='add')
    mods[('glm',tgt)]=m1.predict(Xt).values
    gb=lgb.LGBMRegressor(objective='poisson',n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=50,subsample=.8,subsample_freq=1,verbose=-1).fit(tr[F],tr[tgt])
    mods[('gbm',tgt)]=gb.predict(te[F])
for kind,lab in [('glm','Poisson regression'),('gbm','LightGBM (Poisson)')]:
    # target-matched model per outcome
    out={}
    for t in ['y_inj','y_ksi','y_vru']:
        s=mods[(kind,t)]; y=te[t].values
        out[t]={'top5':cap(s,y,.05),'top10':cap(s,y,.10),'rho':float(spearmanr(s,y)[0])}
    res[lab+' (matched target)']=out
# mean abs error injuries
for kind in ['glm','gbm']:
    res[f'mae_{kind}']=float(np.abs(mods[(kind,'y_inj')]-te.y_inj).mean())
res['mae_last']=float(np.abs(te.inj_l1-te.y_inj).mean()); res['mae_l5']=float(np.abs(te.inj_l5/5-te.y_inj).mean())
res['n_cellyears']=int(len(te)); res['n_cells']=int(te.cell.nunique())
json.dump(res,open('forecast.json','w'),indent=1)
for k,v in res.items(): print(k,v if not isinstance(v,dict) else {a:{b:round(c,3) for b,c in x.items()} for a,x in v.items()})
