import pandas as pd,numpy as np,pickle,warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from catboost import CatBoostClassifier
c=pd.read_pickle('crashes_clean.pkl'); c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')].copy()
c['ward']=c.WARD.str.extract(r'(\d)')[0].astype(float); c['wd']=c.date.dt.weekday; c['off']=c.OFFINTERSECTION.fillna(0)
cell=c.groupby(['cell','year']).agg(n=('inj','size'),i=('inj','sum')).reset_index().sort_values(['cell','year'])
cell['cn']=cell.groupby('cell').n.cumsum()-cell.n; cell['ci']=cell.groupby('cell').i.cumsum()-cell.i
c=c.merge(cell[['cell','year','cn','ci']],on=['cell','year'],how='left'); c['cell_n']=c.cn; c['cell_rate']=(c.ci+1.25)/(c.cn+5)
base=['TOTAL_VEHICLES','TOTAL_BICYCLES','TOTAL_PEDESTRIANS','speeding','impaired','off','month','wd','ward']; hist=['cell_n','cell_rate']; F=base+hist
tr=c.year.between(2016,2021); te=c.date>='2023-01-01'
def cb(): return CatBoostClassifier(iterations=300,depth=6,learning_rate=0.06,verbose=0,random_seed=0,thread_count=-1)
def lg(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
out={}
# learning curve
Xtr=c.loc[tr,F].astype(float); ytr=c.inj[tr].values; Xte=c.loc[te,F].astype(float); yte=c.inj[te].values
rng=np.random.default_rng(0); rows=[]
for n in [1000,2500,5000,10000,25000,50000,100000,len(Xtr)]:
    reps=1 if n==len(Xtr) else 5
    for r in range(reps):
        ix=rng.choice(len(Xtr),n,replace=False) if n<len(Xtr) else np.arange(len(Xtr))
        for name,m in [('Logistic',lg()),('CatBoost',cb())]:
            A=Xtr.iloc[ix]; A=A.fillna(-1) if name=='Logistic' else A
            m.fit(A,ytr[ix]); p=m.predict_proba(Xte.fillna(-1) if name=='Logistic' else Xte)[:,1]
            rows.append(dict(n=n,model=name,rep=r,auc=roc_auc_score(yte,p),prauc=average_precision_score(yte,p)))
lc=pd.DataFrame(rows); s=lc.groupby(['model','n'])[['auc','prauc']].agg(['mean','std']).round(4); print(s); out['lc']=lc
# cross-ward-group transport (no ward, no cell history)
grp={1:'W1–3',2:'W1–3',3:'W1–3',4:'W4–6',5:'W4–6',6:'W4–6',7:'W7–8',8:'W7–8'}; c['grp']=c.ward.map(grp)
fb=base[:-1]; mat={}
for a in ['W1–3','W4–6','W7–8']:
    m=cb().fit(c.loc[(c.grp==a)&(c.year<=2022),fb].astype(float),c.inj[(c.grp==a)&(c.year<=2022)])
    for b in ['W1–3','W4–6','W7–8']:
        mk=(c.grp==b)&te; mat[(a,b)]=roc_auc_score(c.inj[mk],m.predict_proba(c.loc[mk,fb].astype(float))[:,1])
mat=pd.Series(mat).unstack(); print(mat.round(3)); out['xward']=mat
# rolling origin
rows=[]
for Y in range(2019,2026):
    trm=c.year.between(2016,Y-1); tem=(c.date>=f'{Y}-01-01')&(c.date<f'{Y+1}-01-01')
    for name,m in [('Logistic',lg()),('CatBoost',cb())]:
        A=c.loc[trm,F].astype(float); B=c.loc[tem,F].astype(float)
        if name=='Logistic': A=A.fillna(-1);B=B.fillna(-1)
        m.fit(A,c.inj[trm]); p=m.predict_proba(B)[:,1]
        rows.append(dict(year=Y,model=name,n=int(tem.sum()),prev=c.inj[tem].mean(),auc=roc_auc_score(c.inj[tem],p),prauc=average_precision_score(c.inj[tem],p)))
ro=pd.DataFrame(rows); print(ro.round(3)); out['ro']=ro
# calibration by ward (test, CatBoost)
M=pickle.load(open('ml_results.pkl','rb')); t=c[te].copy(); t['p']=M['pe']['CatBoost']
cw=t.groupby('ward').agg(n=('inj','size'),obs=('inj','mean'),pred=('p','mean')).round(4); print(cw); out['calw']=cw
# MDE
R=pickle.load(open('did2_results.pkl','rb')); mde={}
for rad in [100,250]:
    for o in ['all','inj']:
        v=R[rad]['main'][o]; se=(np.log(1+v['hi']/100)-np.log(1+v['lo']/100))/(2*1.96); mde[(rad,o)]=dict(se=se,mde=(np.exp(2.8*se)-1)*100,mde_neg=(1-np.exp(-2.8*se))*100)
print(mde); out['mde']=mde
pickle.dump(out,open('extra3.pkl','wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
fig,ax=plt.subplots(1,3,figsize=(7.4,2.8))
for name,col in [('Logistic','#7f7f7f'),('CatBoost','#1f4e79')]:
    g=lc[lc.model==name].groupby('n').auc.agg(['mean','std']).reset_index(); ax[0].errorbar(g.n,g['mean'],yerr=g['std'].fillna(0),marker='o',ms=3,color=col,label=name,lw=1)
ax[0].set_xscale('log'); ax[0].set_xlabel('Training crashes'); ax[0].set_ylabel('Test ROC-AUC'); ax[0].set_title('Learning curve',fontsize=8); ax[0].legend(fontsize=6.5,frameon=False)
for name,col in [('Logistic','#7f7f7f'),('CatBoost','#1f4e79')]:
    g=ro[ro.model==name]; ax[1].plot(g.year,g.auc,marker='o',ms=3,color=col,label=name,lw=1)
ax[1].set_xlabel('Test year (train on all earlier years from 2016)'); ax[1].set_ylabel('ROC-AUC'); ax[1].set_title('Rolling-origin validation',fontsize=8); ax[1].set_ylim(.6,.75)
im=ax[2].imshow(mat.values,cmap='Blues',vmin=.6,vmax=.72); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(mat.columns,fontsize=7); ax[2].set_yticks(range(3)); ax[2].set_yticklabels(mat.index,fontsize=7); ax[2].set_xlabel('Test wards'); ax[2].set_ylabel('Training wards'); ax[2].set_title('Cross-ward transfer (ROC-AUC)',fontsize=8)
for i in range(3):
    for j in range(3): ax[2].text(j,i,f'{mat.values[i,j]:.3f}',ha='center',va='center',fontsize=7)
fig.tight_layout(); fig.savefig('fig9.png'); plt.close()
