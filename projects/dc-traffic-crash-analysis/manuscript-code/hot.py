import pandas as pd, numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
from libpysal.weights import DistanceBand
from esda.getisord import G_Local
c=pd.read_pickle('crashes_clean.pkl'); c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')]
c['cx']=np.floor(c.x/150).astype(int); c['cy']=np.floor(c.y/150).astype(int)
def agg(d): 
    g=d.groupby(['cx','cy']).agg(n=('inj','size'),inj=('inj','sum'),ksi=('ksi','sum')).reset_index(); return g
A=agg(c[c.year<=2020]); B=agg(c[c.year>=2021])
m=A.merge(B,on=['cx','cy'],how='outer',suffixes=('_a','_b')).fillna(0)
for p in 'ab': m['inj_rate_'+p]=np.where(m['n_'+p]>0,m['inj_'+p]/m['n_'+p].clip(lower=1),np.nan)
print('cells',len(m))
def gi(g,col):
    xy=np.c_[(g.cx+.5)*150,(g.cy+.5)*150]; w=DistanceBand(xy,threshold=320,binary=True,silence_warnings=True); 
    G=G_Local(g[col].values.astype(float),w,star=True,permutations=0); return G.Zs
m['z_a']=gi(m,'n_a'); m['z_b']=gi(m,'n_b')
ha=m.z_a>=2.58; hb=m.z_b>=2.58
print('hotspots (z>=2.58) 2016-20:',ha.sum(),' 2021-25:',hb.sum(),' both:',(ha&hb).sum(),' share of 2021-25 hotspots that were hot before: %.2f'%((ha&hb).sum()/hb.sum()))
# weighted injury rate hotspots: cells with >=30 crashes
mm=m[m.n_b>=30]; print('cells >=30 crashes 2021-25:',len(mm))
rho=spearmanr(mm.n_b,mm.inj_rate_b); print('Spearman count vs injury share (>=30 crashes): %.3f p=%.3g'%rho)
top_cnt=mm.nlargest(int(len(mm)*.1),'n_b'); top_rate=mm.nlargest(int(len(mm)*.1),'inj_rate_b')
print('top10%% by count vs by injury share overlap: %.2f'%(len(set(zip(top_cnt.cx,top_cnt.cy))&set(zip(top_rate.cx,top_rate.cy)))/len(top_cnt)))
# persistence: cells >=30 crashes in both periods
bb=m[(m.n_a>=30)&(m.n_b>=30)]; print('count persistence Spearman %.3f ; injury-share persistence %.3f (n=%d)'%(spearmanr(bb.n_a,bb.n_b)[0],spearmanr(bb.inj_rate_a,bb.inj_rate_b)[0],len(bb)))
# top-decile count in 2016-20 -> still top decile 2021-25
t=m[m.n_a>=20]; ta=set(map(tuple,t.nlargest(int(len(t)*.1),'n_a')[['cx','cy']].values)); tb=set(map(tuple,t.nlargest(int(len(t)*.1),'n_b')[['cx','cy']].values)); print('top-decile count persists: %.2f'%(len(ta&tb)/len(ta)))
# share of injuries captured by top 5% cells by count
tot=B.inj.sum(); k=int(len(B)*.05); print('top5%% cells hold %.1f%% of crashes, %.1f%% injuries'%(100*B.nlargest(k,'n').n.sum()/B.n.sum(),100*B.nlargest(k,'n').inj.sum()/tot))
pickle.dump(m,open('hot.pkl','wb'))
