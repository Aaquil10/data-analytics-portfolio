import sys,json,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,precision_recall_curve
from scipy.stats import spearmanr
import prep_city
name=sys.argv[1]; d,lat0,lon0=getattr(prep_city,name)()
R={'city':name,'raw_rows':int(len(d))}
d=d[(d.year>=2016)&(d.year<=2025)].copy()
d=d[d.date<='2025-09-30']
R['rows_2016_2025']=int(len(d))
R['missing_coord_share']=float((d.lat.isna()|d.lon.isna()|(d.lat==0)).mean())
by=d.groupby('year').agg(n=('inj','size'),inj=('inj','mean'),ksi=('ksi','mean'),vru=('vru','mean'),time=('has_time','mean'))
R['by_year']=by.round(4).reset_index().to_dict('records')
d['hour_ok']=d.has_time
ok=d.lat.between(lat0-0.6,lat0+0.6)&d.lon.between(lon0-0.8,lon0+0.8)
R['coord_outside_share']=float((~ok&d.lat.notna()).mean())
d=d[ok].copy()
d['x']=(d.lon-lon0)*111320*np.cos(np.radians(lat0)); d['y']=(d.lat-lat0)*110574
d['cell']=(d.x//150).astype(int).astype(str)+'_'+(d.y//150).astype(int).astype(str)
d['month']=d.date.dt.month; d['wd']=d.date.dt.weekday
R['n_analysis']=int(len(d)); R['prev_inj']=float(d.inj.mean()); R['prev_ksi']=float(d.ksi.mean())
R['vru_share_all']=float(d.vru.mean()); R['vru_share_inj']=float(d.vru[d.inj==1].mean()); R['vru_share_ksi']=float(d.vru[d.ksi==1].mean())
R['vru_share_fatal_or_ksi_def']='fatal only' if name=='nyc' else 'fatal or incapacitating'
# cell history features from prior years only
cy=d.groupby(['cell','year']).agg(n=('inj','size'),i=('inj','sum')).reset_index()
cy=cy.sort_values(['cell','year']); cy['cn']=cy.groupby('cell').n.cumsum()-cy.n; cy['ci']=cy.groupby('cell').i.cumsum()-cy.i
d=d.merge(cy[['cell','year','cn','ci']],on=['cell','year'],how='left')
pool=d[d.year<=2021].inj.mean(); d['cell_n']=d.cn; d['cell_rate']=(d.ci+20*pool)/(d.cn+20)
d['hour_f']=np.where(d.hour_ok,d.hour,-1)
area=pd.get_dummies(d.area,prefix='a').astype(float)
base=['veh','speed','month','wd']
if name in('chi','dc'): base+=['vru','ped']
if name=='nyc': base+=['twowheel','heavy','alcohol']
Xg=pd.concat([d[base+['cell_n','cell_rate']],area],axis=1); Xg['veh']=Xg.veh.clip(0,6)
Xl=pd.concat([d[base],area,pd.get_dummies(d.month,prefix='m').astype(float)],axis=1); Xl['veh']=Xl.veh.clip(0,6)
Xl['cell_rate']=d.cell_rate
tr=(d.year<=2021).values; va=(d.year==2022).values; te=(d.date>='2023-01-01').values
R['n_train']=int(tr.sum()); R['n_test']=int(te.sum()); R['test_prev']=float(d.inj[te].mean())
def lg(X,y,Xt):
    from sklearn.preprocessing import StandardScaler
    sc=StandardScaler().fit(X); m=LogisticRegression(max_iter=300,C=1.0).fit(sc.transform(X),y); return m.predict_proba(sc.transform(Xt))[:,1]
def gb(X,y,Xt,Xv=None,yv=None):
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.8,verbose=-1,n_jobs=4)
    m.fit(X,y,eval_set=[(Xv,yv)] if Xv is not None else None,callbacks=[lgb.early_stopping(30,verbose=False)] if Xv is not None else None); return m.predict_proba(Xt)[:,1]
def metrics(y,p):
    pr,rc,_=precision_recall_curve(y,p); 
    def flag(recall):
        o=np.argsort(-p); cs=np.cumsum(y[o])/y.sum(); k=np.searchsorted(cs,recall)+1; return float(k/len(y)),float(cs[k-1]*y.sum()/k)
    f50=flag(.5); f80=flag(.8)
    return {'auc':float(roc_auc_score(y,p)),'prauc':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'prev':float(y.mean()),'share_flagged_r50':f50[0],'prec_r50':f50[1],'share_flagged_r80':f80[0],'prec_r80':f80[1],
      'top10_capture':float(y[np.argsort(-p)[:int(.1*len(y))]].sum()/y.sum())}
for tgt in ['inj','ksi']:
    y=d[tgt].values; out={}
    pl=lg(Xl[tr],y[tr],Xl[te]); out['Logistic regression']=metrics(y[te],pl)
    pg=gb(Xg[tr],y[tr],Xg[te],Xg[va],y[va]); out['LightGBM']=metrics(y[te],pg)
    out['LightGBM no cell history']=metrics(y[te],gb(Xg.drop(columns=['cell_n','cell_rate'])[tr],y[tr],Xg.drop(columns=['cell_n','cell_rate'])[te],Xg.drop(columns=['cell_n','cell_rate'])[va],y[va]))
    # calibration slope-ish: decile obs vs pred
    q=pd.qcut(pd.Series(pg[:]),10,labels=False,duplicates='drop'); R['cal_'+tgt]=[[float(pg[q==k].mean()),float(y[te][q==k].mean())] for k in sorted(q.unique())]
    R['models_'+tgt]=out
# temporal stability, per test year
yy=d.inj.values; pg=gb(Xg[tr],yy[tr],Xg[te],Xg[va],yy[va]); R['by_test_year']={int(k):float(roc_auc_score(yy[te][d.year.values[te]==k],pg[d.year.values[te]==k])) for k in sorted(set(d.year.values[te]))}
# rolling origin
ro={}
for Y in range(2019,2026):
    a=(d.year<Y).values;b=(d.year==Y).values
    if b.sum()<500:continue
    ro[Y]=float(roc_auc_score(yy[b],lg(Xl[a],yy[a],Xl[b])))
R['rolling_logit']=ro
# learning curve (logistic)
rng=np.random.default_rng(1);lc={};ti=np.where(tr)[0]
for n in [1000,2500,10000,50000,len(ti)]:
    v=[]
    for r in range(5 if n<len(ti) else 1):
        s=rng.choice(ti,min(n,len(ti)),replace=False); v.append(roc_auc_score(yy[te],lg(Xl.iloc[s],yy[s],Xl[te])))
    lc[int(n)]=float(np.mean(v))
R['learning_curve_logit']=lc
# area transfer: train on one area group, test another
areas=d.area.values; ua=pd.Series(areas[te]).value_counts().index[:5].tolist()
Xn=Xl.drop(columns=['cell_rate'])
tm={}
for a in ua:
    for b in ua:
        mtr=tr&(areas==a); mte=te&(areas==b)
        if mtr.sum()>2000 and mte.sum()>2000: tm[f'{a}->{b}']=float(roc_auc_score(yy[mte],lg(Xn[mtr],yy[mtr],Xn[mte])))
R['area_transfer']=tm
# hotspots in cells with >=30 crashes, 2021-2025 vs counts
h=d[d.year>=2021].groupby('cell').agg(n=('inj','size'),i=('inj','mean')).query('n>=30')
R['hot_cells']=int(len(h)); R['hot_rho_count_vs_injshare']=float(spearmanr(h.n,h.i)[0])
k=int(len(h)*.1); R['hot_top_decile_overlap_raw']=float(len(set(h.n.nlargest(k).index)&set(h.i.nlargest(k).index))/k)
m=h.i.mean(); var=h.i.var(); 
# EB: prior strength from beta moments
nbar=h.n.mean(); a_=m*(m*(1-m)/var-1); s=max((m*(1-m)/var-1),1) 
w=h.n/(h.n+max(s,1)); eb=w*h.i+(1-w)*m
R['hot_eb_prior_strength']=float(max(s,1)); R['hot_top_decile_overlap_eb']=float(len(set(h.n.nlargest(k).index)&set(eb.nlargest(k).index))/k)
# persistence 2016-20 -> 2021-25 count
h1=d[d.year<=2020].groupby('cell').size(); h2=d[d.year>=2021].groupby('cell').size()
j=pd.concat([h1,h2],axis=1).dropna(); j.columns=['a','b']; R['hot_count_persist_rho']=float(spearmanr(j.a,j.b)[0])
# screening validity: rank on 2016-20 counts -> share of 2021-25 injuries
inj2=d[(d.year>=2021)&(d.inj==1)].groupby('cell').size(); c1=d[d.year<=2020].groupby('cell').size()
J=pd.concat([c1,inj2],axis=1).fillna(0); J.columns=['c','i']; J=J[J.c>0]
for q in [.05,.10]:
    kk=int(len(J)*q); R[f'screen_top{int(q*100)}']=float(J.i.loc[J.c.nlargest(kk).index].sum()/J.i.sum())
# covid
mm=d.groupby(d.date.dt.to_period('M')).agg(n=('inj','size'),i=('inj','sum'),k=('ksi','sum'))
a=mm.loc['2020-03':'2020-12'].mean(); b=mm.loc['2019-03':'2019-12'].mean()
R['covid_2020_vs_2019']={'crashes':float(a.n/b.n-1),'injury':float(a.i/b.i-1),'ksi':float(a.k/b.k-1)}
json.dump(R,open(f'rep_{name}.json','w'),indent=1,default=str)
print(json.dumps({k:v for k,v in R.items() if k not in['by_year','cal_inj','cal_ksi']},indent=1,default=str)[:6000])
