import pandas as pd, numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,precision_recall_fscore_support
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
c=pd.read_pickle('crashes_clean.pkl')
c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')].copy()
c['ward']=c.WARD.str.extract(r'(\d)')[0].astype(float)
c['wd']=c.weekday.map({d:i for i,d in enumerate(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])}) if c.weekday.dtype==object or True else c.weekday
c['wd']=c.date.dt.weekday
c['off']=c.OFFINTERSECTION.fillna(0)
# expanding historical cell rates from prior calendar years only
cell=c.groupby(['cell','year']).agg(n=('inj','size'),i=('inj','sum')).reset_index()
cell=cell.sort_values(['cell','year']); cell['cn']=cell.groupby('cell').n.cumsum()-cell.n; cell['ci']=cell.groupby('cell').i.cumsum()-cell.i
c=c.merge(cell[['cell','year','cn','ci']],on=['cell','year'],how='left')
pr=c.groupby('year').inj.mean(); 
c['cell_n']=c.cn; c['cell_rate']=(c.ci+5*0.25)/(c.cn+5)   # shrunk toward 0.25
base=['TOTAL_VEHICLES','TOTAL_BICYCLES','TOTAL_PEDESTRIANS','speeding','impaired','off','month','wd','ward']
hist=['cell_n','cell_rate']; wx=['temp','precip','snow','visibility']
tr=c.year.between(2016,2021); va=c.year==2022; te=(c.date>='2023-01-01')
def models(): return {
 'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
 'RandomForest':RandomForestClassifier(300,min_samples_leaf=20,n_jobs=-1,random_state=0),
 'XGBoost':XGBClassifier(n_estimators=400,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,n_jobs=-1,eval_metric='logloss',random_state=0),
 'CatBoost':CatBoostClassifier(iterations=500,depth=6,learning_rate=0.05,verbose=0,random_seed=0,thread_count=-1)}
def bestthr(y,p):
    g=np.linspace(0.05,0.8,76); f=[precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)[2] for t in g]; return g[int(np.argmax(f))]
def boot(y,p,B=200,seed=0):
    rng=np.random.default_rng(seed); n=len(y); a=[];b=[]
    for _ in range(B):
        i=rng.integers(0,n,n); 
        if y[i].min()==y[i].max(): continue
        a.append(roc_auc_score(y[i],p[i])); b.append(average_precision_score(y[i],p[i]))
    return np.percentile(a,[2.5,97.5]),np.percentile(b,[2.5,97.5])
def run(target,feats,name,data=c,trm=tr,vam=va,tem=te,keep=False):
    rows=[];preds={};fit={}
    X=data[feats].astype(float); y=data[target].values
    for mn,m in models().items():
        Xt=X[trm].fillna(-1) if mn in('Logistic','RandomForest') else X[trm]
        Xv=X[vam].fillna(-1) if mn in('Logistic','RandomForest') else X[vam]
        Xe=X[tem].fillna(-1) if mn in('Logistic','RandomForest') else X[tem]
        m.fit(Xt,y[trm]); pv=m.predict_proba(Xv)[:,1]; pe=m.predict_proba(Xe)[:,1]
        t=bestthr(y[vam],pv); P,R,F,_=precision_recall_fscore_support(y[tem],pe>=t,average='binary',zero_division=0)
        ca,cb=boot(y[tem],pe)
        rows.append(dict(setup=name,target=target,model=mn,prev=y[tem].mean(),auc=roc_auc_score(y[tem],pe),auc_lo=ca[0],auc_hi=ca[1],prauc=average_precision_score(y[tem],pe),pr_lo=cb[0],pr_hi=cb[1],brier=brier_score_loss(y[tem],pe),thr=t,precision=P,recall=R,f1=F))
        preds[mn]=pe; fit[mn]=m
    return pd.DataFrame(rows),preds,fit
allr=[]
# baselines
yte=c.inj[te].values
print('prevalence test',yte.mean(),'train',c.inj[tr].mean())
# primary
r,pe,fit=run('inj',base+hist,'main (no weather, no hour)'); allr.append(r)
# without cell history
r2,_,_=run('inj',base,'no cell history'); allr.append(r2)
# KSI
r3,pk,fitk=run('ksi',base+hist,'main'); allr.append(r3)
# weather ablation on <=2024 data
d=c[c.year<=2024]; 
r4,_,_=run('inj',base+hist,'<=2024 no weather',data=d,trm=d.year.between(2016,2021),vam=d.year==2022,tem=d.year>=2023); allr.append(r4)
r5,_,_=run('inj',base+hist+wx,'<=2024 with weather',data=d,trm=d.year.between(2016,2021),vam=d.year==2022,tem=d.year>=2023); allr.append(r5)
# time-of-day 2022+ : train 2022-H1.. use 2022-2023 train, 2024 val, 2025 test
e=c[(c.year>=2022)&c.has_time].copy(); e['night']=((e.hour<6)|(e.hour>=20)).astype(int); e['hr']=e.hour
f1=base+hist; f2=f1+['hr','night']
m1=e.year.isin([2022,2023]); m2=e.year==2024; m3=e.year==2025
r6,_,_=run('inj',f1,'2022+ no hour',data=e,trm=m1,vam=m2,tem=m3); allr.append(r6)
r7,_,_=run('inj',f2,'2022+ with hour',data=e,trm=m1,vam=m2,tem=m3); allr.append(r7)
# ward-based spatial CV (leave-one-ward-out), CatBoost inj, no cell history
sp=[]
for w in sorted(c.ward.dropna().unique()):
    trw=(c.ward!=w)&(c.year<=2022); tew=(c.ward==w)&(c.year>=2023)
    m=CatBoostClassifier(iterations=300,depth=6,learning_rate=0.05,verbose=0,random_seed=0,thread_count=-1).fit(c.loc[trw,base[:-1]],c.inj[trw])
    p=m.predict_proba(c.loc[tew,base[:-1]])[:,1]; sp.append(dict(ward=int(w),auc=roc_auc_score(c.inj[tew],p),prauc=average_precision_score(c.inj[tew],p),prev=c.inj[tew].mean()))
sp=pd.DataFrame(sp); print(sp.round(3).to_string())
res=pd.concat(allr); pd.set_option('display.width',250); print(res.round(3).to_string())
# rule baseline: any pedestrian/bicycle involved
rule=((c.TOTAL_PEDESTRIANS[te]>0)|(c.TOTAL_BICYCLES[te]>0)).astype(int).values
P,R,F,_=precision_recall_fscore_support(yte,rule,average='binary'); print('rule ped/bike -> inj: P %.3f R %.3f F1 %.3f AUC %.3f'%(P,R,F,roc_auc_score(yte,rule)))
# SHAP for CatBoost main
import shap
Xs=c.loc[te,base+hist].astype(float).sample(5000,random_state=0)
sv=shap.TreeExplainer(fit['CatBoost']).shap_values(Xs); imp=pd.Series(np.abs(sv).mean(0),index=base+hist).sort_values(ascending=False); print(imp.round(4))
# calibration
from sklearn.calibration import calibration_curve
cal={mn:calibration_curve(yte,p,n_bins=10,strategy='quantile') for mn,p in pe.items()}
pickle.dump(dict(res=res,sp=sp,imp=imp,cal=cal,sv=sv,Xs=Xs,rule=(P,R,F),pe=pe,yte=yte,pk=pk,ykte=c.ksi[te].values),open('ml_results.pkl','wb'))
