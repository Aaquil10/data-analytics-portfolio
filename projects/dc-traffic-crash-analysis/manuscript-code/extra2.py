import pandas as pd,numpy as np,pickle,warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy.stats import spearmanr
c=pd.read_pickle('crashes_clean.pkl'); c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')].copy()
c['ward']=c.WARD.str.extract(r'(\d)')[0].astype(float); c['wd']=c.date.dt.weekday; c['off']=c.OFFINTERSECTION.fillna(0)
cell=c.groupby(['cell','year']).agg(n=('inj','size'),i=('inj','sum')).reset_index().sort_values(['cell','year'])
cell['cn']=cell.groupby('cell').n.cumsum()-cell.n; cell['ci']=cell.groupby('cell').i.cumsum()-cell.i
c=c.merge(cell[['cell','year','cn','ci']],on=['cell','year'],how='left'); c['cell_n']=c.cn; c['cell_rate']=(c.ci+1.25)/(c.cn+5)
base=['TOTAL_VEHICLES','TOTAL_BICYCLES','TOTAL_PEDESTRIANS','speeding','impaired','off','month','wd','ward']; hist=['cell_n','cell_rate']; F=base+hist
tr=c.year.between(2016,2021); va=c.year==2022; te=c.date>='2023-01-01'
out={}
# 1 descriptive
d=c.groupby('year').agg(n=('inj','size'),inj=('inj','mean'),ksi=('ksi','mean'),ped=('TOTAL_PEDESTRIANS',lambda x:(x>0).mean()),bike=('TOTAL_BICYCLES',lambda x:(x>0).mean()),spd=('speeding','mean'),imp=('impaired','mean')).round(4); print(d); out['desc']=d
per=pd.DataFrame({k:[m.sum(),c.inj[m].mean(),c.ksi[m].mean(),(c.TOTAL_PEDESTRIANS[m]>0).mean(),(c.TOTAL_BICYCLES[m]>0).mean(),c.speeding[m].mean(),c.impaired[m].mean(),(c.TOTAL_VEHICLES[m]).mean(),c.off[m].mean()] for k,m in [('train',tr),('val',va),('test',te)]},index=['n','inj','ksi','ped','bike','spd','imp','veh','off']).T; print(per.round(3)); out['per']=per
# 2 more algorithms
X=c[F].astype(float); y=c.inj.values; rows=[]
Xf=X.fillna(-1)
lg=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,subsample=0.8,colsample_bytree=0.8,random_state=0,verbose=-1).fit(X[tr],y[tr]); p_l=lg.predict_proba(X[te])[:,1]
mlp=make_pipeline(StandardScaler(),MLPClassifier((64,32),early_stopping=True,max_iter=200,random_state=0)).fit(Xf[tr],y[tr]); p_m=mlp.predict_proba(Xf[te])[:,1]
M=pickle.load(open('ml_results.pkl','rb')); pe=M['pe']; yte=y[te]
ens=(pe['CatBoost']+pe['XGBoost']+pe['RandomForest']+pe['Logistic'])/4
for n,p in [('LightGBM',p_l),('MLP (64-32)',p_m),('Average ensemble (4 models)',ens)]:
    rows.append(dict(model=n,auc=roc_auc_score(yte,p),prauc=average_precision_score(yte,p),brier=brier_score_loss(yte,p)))
print(pd.DataFrame(rows).round(4)); out['alg']=pd.DataFrame(rows)
# pedestrian/cyclist subgroup performance (CatBoost)
t=c[te].copy(); t['p']=pe['CatBoost']; sub={}
for nm,mask in [('Vulnerable road user involved',(t.TOTAL_PEDESTRIANS>0)|(t.TOTAL_BICYCLES>0)),('Motor-vehicle only',(t.TOTAL_PEDESTRIANS==0)&(t.TOTAL_BICYCLES==0)),('Single vehicle',(t.TOTAL_VEHICLES==1)&(t.TOTAL_PEDESTRIANS==0)&(t.TOTAL_BICYCLES==0)),('Two or more vehicles',(t.TOTAL_VEHICLES>=2)&(t.TOTAL_PEDESTRIANS==0)&(t.TOTAL_BICYCLES==0))]:
    s=t[mask]; sub[nm]=dict(n=len(s),prev=s.inj.mean(),auc=roc_auc_score(s.inj,s.p),prauc=average_precision_score(s.inj,s.p))
sub=pd.DataFrame(sub).T; print(sub.round(3)); out['sub']=sub
# 3 ordered logit
def lvl(r): return 2 if (r.fatalities>0 or r.majorinjuries>0) else (1 if r.minorinjuries>0 else 0)
c['sev3']=np.where((c.fatalities.fillna(0)>0)|(c.majorinjuries.fillna(0)>0),2,np.where(c.minorinjuries.fillna(0)>0,1,0))
print(c.sev3.value_counts(normalize=True).round(4))
Z=pd.concat([c[['TOTAL_VEHICLES','TOTAL_BICYCLES','TOTAL_PEDESTRIANS','speeding','impaired','off']].astype(float),pd.get_dummies(c.ward,prefix='ward',drop_first=True).astype(float)],axis=1)
Z['cell_rate_logit']=np.log(c.cell_rate/(1-c.cell_rate)); 
zt=Z[tr]; mod=OrderedModel(c.sev3[tr].values,zt,distr='logit').fit(method='bfgs',disp=False,maxiter=300)
se=mod.bse[:len(zt.columns)]; co=mod.params[:len(zt.columns)]
orr=pd.DataFrame({'OR':np.exp(co),'lo':np.exp(co-1.96*se),'hi':np.exp(co+1.96*se),'p':mod.pvalues[:len(zt.columns)]}); print(orr.round(3)); out['ologit']=orr
pr=mod.predict(Z[te]); pr=np.asarray(pr); pinj=1-pr[:,0]; pk=pr[:,2]
out['olog_test']=dict(auc_inj=roc_auc_score(yte,pinj),pr_inj=average_precision_score(yte,pinj),auc_ksi=roc_auc_score(c.ksi[te],pk),pr_ksi=average_precision_score(c.ksi[te],pk)); print(out['olog_test'])
# 4 EB hotspots
c['cx']=np.floor(c.x/150).astype(int); c['cy']=np.floor(c.y/150).astype(int)
def agg(m): return c[m].groupby(['cx','cy']).agg(n=('inj','size'),i=('inj','sum')).reset_index()
A=agg(c.year<=2020); B=agg(c.year>=2021)
def eb(df):
    d=df[df.n>=10]; p=d.i.sum()/d.n.sum(); r=d.i/d.n; var=((r-p)**2*d.n).sum()/d.n.sum()-p*(1-p)*(len(d)/d.n.sum()); k=max(p*(1-p)/max(var,1e-6)-1,5)  # prior strength
    df=df.copy(); df['eb']=(df.i+p*k)/(df.n+k); df['raw']=df.i/df.n; return df,k,p
A,kA,pA=eb(A); B,kB,pB=eb(B); print('prior strength',kA,kB)
m=A.merge(B,on=['cx','cy'],suffixes=('_a','_b'))
m=m[(m.n_a>=30)&(m.n_b>=30)]
res={'n':len(m),'raw_persist':spearmanr(m.raw_a,m.raw_b)[0],'eb_persist':spearmanr(m.eb_a,m.eb_b)[0],'count_persist':spearmanr(m.n_a,m.n_b)[0]}
mb=B[B.n>=30]; res['rho_count_raw']=spearmanr(mb.n,mb.raw)[0]; res['rho_count_eb']=spearmanr(mb.n,mb.eb)[0]
k=int(len(mb)*.1); top=lambda d,col: set(map(tuple,d.nlargest(k,col)[['cx','cy']].values)); res['overlap_count_eb']=len(top(mb,'n')&top(mb,'eb'))/k; res['overlap_count_raw']=len(top(mb,'n')&top(mb,'raw'))/k
ta=set(map(tuple,m.nlargest(int(len(m)*.1),'eb_a')[['cx','cy']].values)); tb=set(map(tuple,m.nlargest(int(len(m)*.1),'eb_b')[['cx','cy']].values)); res['eb_top_decile_persist']=len(ta&tb)/len(ta)
ta=set(map(tuple,m.nlargest(int(len(m)*.1),'raw_a')[['cx','cy']].values)); tb=set(map(tuple,m.nlargest(int(len(m)*.1),'raw_b')[['cx','cy']].values)); res['raw_top_decile_persist']=len(ta&tb)/len(ta)
rng=np.random.default_rng(0); bs=[]
for _ in range(1000):
    s=mb.sample(len(mb),replace=True,random_state=int(rng.integers(1e9))); bs.append(spearmanr(s.n,s.eb)[0])
res['rho_count_eb_ci']=list(np.percentile(bs,[2.5,97.5])); res['priorK']=(kA,kB); print(res); out['eb']=res
pickle.dump(out,open('extra2.pkl','wb'))
# 5 figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
tm=c[c.has_time&(c.year>=2022)].copy(); tm['hr']=tm.hour.astype(int)
hm=tm.pivot_table(index='wd',columns='hr',values='inj',aggfunc='mean')*100; cn=tm.pivot_table(index='wd',columns='hr',values='inj',aggfunc='size')
fig,ax=plt.subplots(1,2,figsize=(7.4,3),gridspec_kw={'width_ratios':[1,1.35]})
yy=d; ax[0].bar(yy.index,yy.n/1000,color='#1f4e79'); ax[0].set_ylabel('Crashes (thousands)'); ax2=ax[0].twinx(); ax2.plot(yy.index,yy.inj*100,color='#c0504d',marker='o',ms=3); ax2.set_ylabel('Injury share (%)',color='#c0504d'); ax2.set_ylim(0,40); ax2.spines['top'].set_visible(False); ax[0].set_title('Crashes and injury share by year',fontsize=8); ax[0].tick_params(axis='x',rotation=60)
im=ax[1].imshow(hm.values,aspect='auto',cmap='YlOrRd',vmin=15,vmax=40); ax[1].set_yticks(range(7)); ax[1].set_yticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); ax[1].set_xlabel('Hour of day'); ax[1].set_title('Injury share by hour and weekday (2022–25)',fontsize=8); plt.colorbar(im,ax=ax[1],label='%',shrink=.8)
fig.tight_layout(); fig.savefig('fig7.png'); plt.close()
lab={'TOTAL_PEDESTRIANS':'Pedestrians involved','TOTAL_VEHICLES':'Vehicles involved','TOTAL_BICYCLES':'Cyclists involved','cell_rate':'Prior injury rate (cell)','cell_n':'Prior crash count (cell)','off':'Off-intersection','ward':'Ward','month':'Month','wd':'Weekday','speeding':'Speeding flag','impaired':'Impaired flag'}
Xs=M['Xs'].rename(columns=lab); plt.figure(figsize=(6.2,3.6)); shap.summary_plot(M['sv'],Xs,show=False,plot_size=None,max_display=11); plt.tight_layout(); plt.savefig('fig8.png',dpi=200); plt.close()
