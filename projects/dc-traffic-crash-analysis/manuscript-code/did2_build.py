import pandas as pd, numpy as np, pickle
from sklearn.neighbors import BallTree
exec(open('did_build.py').read().split("# candidate control cells")[0])
ct=BallTree(c[['x','y']].values)
gx=np.floor(c.x/75).astype(int); gy=np.floor(c.y/75).astype(int)
cells=pd.DataFrame({'gx':gx,'gy':gy}).drop_duplicates(); cells['x']=(cells.gx+.5)*75; cells['y']=(cells.gy+.5)*75
dist,_=tc.query(cells[['x','y']].values,k=1); cells=cells[dist[:,0]>300].reset_index(drop=True)
# ward by nearest crash
_,ii=ct.query(cells[['x','y']].values,k=1); cells['ward']=c.WARD.values[ii[:,0]]
print('candidates',len(cells))
def panel(pts,rad):
    ind=ct.query_radius(pts,r=rad); ci=c.mi.values
    out={k:np.zeros((len(pts),NM),dtype=np.int16) for k in ['all','inj','spd','vru','ksi']}
    arr={'inj':c.inj.values,'spd':c.speeding.values,'vru':c.vru.values,'ksi':c.ksi.values}
    for i,ix in enumerate(ind):
        if len(ix)==0: continue
        m=ci[ix]; out['all'][i]=np.bincount(m,minlength=NM)
        for k,v in arr.items(): out[k][i]=np.bincount(m,weights=v[ix],minlength=NM)
    return out
res={}
for rad in [100,250]:
    res[rad]=(panel(s[['x','y']].values,rad),panel(cells[['x','y']].values,rad)); print(rad)
pickle.dump({'sites':s,'cells':cells,'res':res,'NM':NM},open('did2_panels.pkl','wb'))
