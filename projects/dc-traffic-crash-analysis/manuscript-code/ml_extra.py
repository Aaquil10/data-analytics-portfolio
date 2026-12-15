import pandas as pd,numpy as np,pickle
from sklearn.metrics import roc_auc_score,precision_recall_curve,average_precision_score
M=pickle.load(open('ml_results.pkl','rb')); c=pd.read_pickle('crashes_clean.pkl'); c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')]
t=c[c.date>='2023-01-01'].copy(); p=M['pe']['CatBoost']; y=M['yte']; assert len(t)==len(y) and (t.inj.values==y).all()
t['p']=p; t['y']=y; t['ward']=t.WARD.str.extract(r'(\d)')[0]
out={}
# operating points
P,R,T=precision_recall_curve(y,p); rows=[]
for r in [0.5,0.7,0.8,0.888,0.95]:
    i=np.where(R>=r)[0][-1]; rows.append(dict(recall=r,precision=P[i],thr=T[min(i,len(T)-1)],flag_share=(p>=T[min(i,len(T)-1)]).mean()))
op=pd.DataFrame(rows); print(op.round(3)); out['op']=op
# capture
o=np.argsort(-p); cum=np.cumsum(y[o])/y.sum(); fr=np.arange(1,len(y)+1)/len(y)
cap={q:cum[int(q*len(y))-1] for q in [.05,.1,.2,.3,.5]}; print('capture',{k:round(v,3) for k,v in cap.items()}); out['cap']=cap; out['curve']=(fr[::50],cum[::50])
# by year, ward
yr=t.groupby('year').apply(lambda d: pd.Series(dict(n=len(d),prev=d.y.mean(),auc=roc_auc_score(d.y,d.p),prauc=average_precision_score(d.y,d.p)))); print(yr.round(3)); out['yr']=yr
wd=t.groupby('ward').apply(lambda d: pd.Series(dict(n=len(d),prev=d.y.mean(),auc=roc_auc_score(d.y,d.p)))); print(wd.round(3)); out['wd']=wd
# fixed-recall alternative: a "flag everything with ped/bike or >=2 vehicles" baseline
rule=((t.TOTAL_PEDESTRIANS>0)|(t.TOTAL_BICYCLES>0)).astype(int)
print('rule prec/recall',(t.y[rule==1].mean(), rule[t.y==1].mean()))
# decision curve net benefit
th=np.linspace(.05,.6,12); nb=[]; N=len(y)
for q in th:
    f=p>=q; tp=(f&(y==1)).sum(); fp=(f&(y==0)).sum(); nb.append((tp/N-fp/N*q/(1-q), y.mean()-(1-y.mean())*q/(1-q)))
out['dca']=(th,np.array(nb)); print(np.round(np.c_[th,np.array(nb)],3))
pickle.dump(out,open('ml_extra.pkl','wb'))
