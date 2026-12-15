import pandas as pd,numpy as np,pickle,warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.neighbors import BallTree
c=pd.read_pickle('crashes_clean.pkl'); c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')].copy()
c['vru']=((c.TOTAL_PEDESTRIANS>0)|(c.TOTAL_BICYCLES>0)).astype(int)
out={}
# A. VRU share of severe outcomes
A={}
for nm,m in [('all 2016-25',c.year>=2016),('test 2023-25',c.date>='2023-01-01')]:
    d=c[m]; A[nm]=dict(vru_share_all=d.vru.mean(),vru_share_inj=d.vru[d.inj==1].mean(),vru_share_ksi=d.vru[d.ksi==1].mean(),vru_share_fatal=d.vru[d.fatal==1].mean(),inj_vru=d.inj[d.vru==1].mean(),inj_nonvru=d.inj[d.vru==0].mean(),ksi_vru=d.ksi[d.vru==1].mean(),ksi_nonvru=d.ksi[d.vru==0].mean(),n_ksi=int(d.ksi.sum()),n_fatal=int(d.fatal.sum()))
print(pd.DataFrame(A).T.round(3)); out['A']=pd.DataFrame(A).T
# B. VRU hotspots
c['cx']=np.floor(c.x/150).astype(int); c['cy']=np.floor(c.y/150).astype(int)
def agg(m): return c[m].groupby(['cx','cy']).agg(n=('inj','size'),v=('vru','sum'),inj=('inj','sum'),ksi=('ksi','sum'),vinj=('inj',lambda s:0)).reset_index()
pa=c.year<=2020; pb=c.year>=2021
Aa=c[pa].groupby(['cx','cy']).agg(n=('inj','size'),v=('vru','sum'),inj=('inj','sum'),ksi=('ksi','sum')).reset_index()
Bb=c[pb].groupby(['cx','cy']).agg(n=('inj','size'),v=('vru','sum'),inj=('inj','sum'),ksi=('ksi','sum')).reset_index()
m=Aa.merge(Bb,on=['cx','cy'],how='outer',suffixes=('_a','_b')).fillna(0)
B={}
tot=m.v_b.sum(); k5=int(len(m)*.05); B['top5pct_VRU_cells_share_VRU_crashes_2021_25']=m.nlargest(k5,'v_b').v_b.sum()/tot
B['top5pct_all_cells_share_VRU_crashes_2021_25']=m.nlargest(k5,'n_b').v_b.sum()/tot
mm=m[(m.v_a>=5)&(m.v_b>=5)]; B['n_cells_v>=5_both']=len(mm); B['VRU_count_persistence_rho']=spearmanr(mm.v_a,mm.v_b)[0]
t=m[(m.n_b>=30)]; k=int(len(t)*.1); a=set(map(tuple,t.nlargest(k,'n_b')[['cx','cy']].values)); b=set(map(tuple,t.nlargest(k,'v_b')[['cx','cy']].values)); B['overlap_top10_all_vs_VRU']=len(a&b)/k
tt=m[m.v_a>=5]; k=int(len(tt)*.1); ta=set(map(tuple,tt.nlargest(k,'v_a')[['cx','cy']].values)); tb=set(map(tuple,tt.nlargest(k,'v_b')[['cx','cy']].values)); B['VRU_top_decile_persistence']=len(ta&tb)/k
ta=set(map(tuple,m[m.n_a>=20].nlargest(int(len(m[m.n_a>=20])*.1),'n_a')[['cx','cy']].values)); tb=set(map(tuple,m[m.n_a>=20].nlargest(int(len(m[m.n_a>=20])*.1),'n_b')[['cx','cy']].values)); B['all_top_decile_persistence']=len(ta&tb)/len(ta)
print(B); out['B']=B
# C. predictive validity of screening methods
cells=m.copy(); cells['x']=(cells.cx+.5)*150; cells['y']=(cells.cy+.5)*150
cells=cells[(cells.n_a>0)].reset_index(drop=True)
allc=m.copy(); allc['x']=(allc.cx+.5)*150; allc['y']=(allc.cy+.5)*150
bt=BallTree(allc[['x','y']].values); ind=bt.query_radius(cells[['x','y']].values,r=330)
cells['nb']=[allc.n_a.values[i].sum()-cells.n_a.values[j] for j,i in enumerate(ind)]; cells['nbi']=[allc.inj_a.values[i].sum()-cells.inj_a.values[j] for j,i in enumerate(ind)]
cells['ward']=cells.merge(c.groupby(['cx','cy']).WARD.agg(lambda s:s.mode().iat[0]).reset_index(),on=['cx','cy'],how='left').WARD.values
cells['lnb']=np.log1p(cells.nb); cells['lnbi']=np.log1p(cells.nbi)
# SPF fitted to period-A injury counts using neighbours + ward (NB); EB combine with own count
def eb_fit(y,df):
    mod=smf.glm(f'{y} ~ lnb + C(ward)',data=df,family=sm.families.Poisson()).fit(); mu=mod.mu
    # overdispersion by method of moments NB2
    alpha=max((((df[y]-mu)**2-mu)/mu**2).mean(),0.01)
    w=1/(1+alpha*mu); return w*mu+(1-w)*df[y],alpha
cells['eb_inj'],al=eb_fit('inj_a',cells); cells['eb_all'],_=eb_fit('n_a',cells); print('alpha',al)
res=[]
for nm,col in [('Raw crash count (2016–20)','n_a'),('Raw injury count (2016–20)','inj_a'),('EB expected injury crashes','eb_inj'),('EB expected crashes','eb_all'),('Raw KSI count (2016–20)','ksi_a')]:
    r={'Method':nm}
    for q in [.05,.10]:
        top=cells.nlargest(int(len(cells)*q),col); r[f'inj@{int(q*100)}']=top.inj_b.sum()/cells.inj_b.sum(); r[f'ksi@{int(q*100)}']=top.ksi_b.sum()/cells.ksi_b.sum()
    r['rho_inj']=spearmanr(cells[col],cells.inj_b)[0]; res.append(r)
res=pd.DataFrame(res); print(res.round(3)); out['C']=res
# D. COVID ITS
mo=c.assign(ym=c.date.dt.to_period('M')).groupby('ym').agg(n=('inj','size'),inj=('inj','sum'),ksi=('ksi','sum'),vru=('vru','sum'),spd=('speeding','sum')).reset_index(); mo['t']=np.arange(len(mo)); mo['moy']=mo.ym.dt.month
mo['acute']=((mo.ym>='2020-03')&(mo.ym<='2020-12')).astype(int); mo['post']=(mo.ym>='2021-01').astype(int)
D={}
for y in ['n','inj','ksi','vru','spd']:
    f=smf.glm(f'{y} ~ t + acute + post + C(moy)',data=mo,family=sm.families.Poisson()).fit(cov_type='HAC',cov_kwds={'maxlags':6})
    for v in ['acute','post']: D[(y,v)]=((np.exp(f.params[v])-1)*100,(np.exp(f.conf_int().loc[v,0])-1)*100,(np.exp(f.conf_int().loc[v,1])-1)*100,f.pvalues[v])
# injury share model (binomial)
mo['non']=mo.n-mo.inj; fb=smf.glm('inj + non ~ t + acute + post + C(moy)',data=mo,family=sm.families.Binomial()).fit(cov_type='HAC',cov_kwds={'maxlags':6})
for v in ['acute','post']: D[('inj_share_OR',v)]=(np.exp(fb.params[v]),np.exp(fb.conf_int().loc[v,0]),np.exp(fb.conf_int().loc[v,1]),fb.pvalues[v])
for k,v in D.items(): print(k,np.round(v,3))
out['D']=D; out['mo']=mo
pickle.dump(out,open('new3.pkl','wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
x=mo.ym.dt.to_timestamp(); fig,ax=plt.subplots(1,2,figsize=(7.4,2.8))
ax[0].plot(x,mo.n/1000,color='#1f4e79'); ax[0].set_ylabel('Crashes per month (thousands)'); ax[0].set_title('Monthly crashes',fontsize=8)
ax[1].plot(x,mo.inj/mo.n*100,color='#c0504d',label='Any injury'); ax[1].plot(x,mo.vru/mo.n*100*3,color='#4f8a3c',label='Ped./cyclist share ×3'); ax[1].set_title('Injury share and vulnerable-road-user share',fontsize=8); ax[1].set_ylabel('%'); ax[1].legend(fontsize=6,frameon=False)
for a in ax: a.axvspan(pd.Timestamp('2020-03-01'),pd.Timestamp('2020-12-31'),color='#cccccc',alpha=.6,lw=0); a.tick_params(axis='x',labelsize=7)
fig.tight_layout(); fig.savefig('fig9.png'); plt.close()
