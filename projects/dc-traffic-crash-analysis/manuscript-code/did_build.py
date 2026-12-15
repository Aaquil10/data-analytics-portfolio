import pandas as pd, numpy as np
from sklearn.neighbors import BallTree
c=pd.read_pickle('crashes_clean.pkl')
c=c[(c.date>='2016-01-01')&(c.date<'2025-10-01')].reset_index(drop=True)
c['mi']=(c.date.dt.year-2016)*12+(c.date.dt.month-1)  # 0..117
NM=c.mi.max()+1
cam=pd.read_csv('/mnt/user-data/attachments/12634c3e-9093-5857-b096-cdf1cea36e61/94e03a1d-Automated_Traffic_Enforcement_Table.csv',encoding='utf-8-sig')
cam=cam[cam.CAMERA_LATITUDE.notna()].copy()
cam['start']=pd.to_datetime(cam.START_DATE,utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
cam['site']=cam.CAMERA_LATITUDE.round(6).astype(str)+'_'+cam.CAMERA_LONGITUDE.round(6).astype(str)
prio={'Red Light':0,'Stop Sign':1,'Truck Restriction':2,'One Way':3,'Speed':4}
cam['p']=cam.ENFORCEMENT_TYPE.map(prio)
s=cam.sort_values(['site','start','p']).groupby('site').agg(start=('start','min'),type=('ENFORCEMENT_TYPE','first'),ntype=('ENFORCEMENT_TYPE','nunique'),ncam=('ENFORCEMENT_TYPE','size'),lat=('CAMERA_LATITUDE','first'),lon=('CAMERA_LONGITUDE','first'),ward=('WARD','first')).reset_index()
lat0=38.9;R=6371000
s['x']=np.radians(s.lon+77.0)*R*np.cos(np.radians(lat0)); s['y']=np.radians(s.lat-lat0)*R
s['smi']=(s.start.dt.year-2016)*12+(s.start.dt.month-1)
print('sites',len(s)); print(s.type.value_counts().to_dict()); print(s.start.min(),s.start.max())
# drop sites whose nearest other camera < 100 m? keep but flag
tc=BallTree(s[['x','y']].values)
d,_=tc.query(s[['x','y']].values,k=2); s['nn_cam_m']=d[:,1]
print('sites with another camera within 200m:',(s.nn_cam_m<200).sum())
# candidate control cells: 150m grid centres with crash history, >300m from any located camera
cx=np.floor(c.x/150).astype(int); cy=np.floor(c.y/150).astype(int)
cells=pd.DataFrame({'cx':cx,'cy':cy}).drop_duplicates()
cells['x']=(cells.cx+0.5)*150; cells['y']=(cells.cy+0.5)*150
dist,_=tc.query(cells[['x','y']].values,k=1); cells['dcam']=dist[:,0]
cells=cells[cells.dcam>300].reset_index(drop=True)
print('candidate cells >300m from cams:',len(cells))
ct=BallTree(c[['x','y']].values)
def counts(points,rad):
    ind=ct.query_radius(points,r=rad)
    return ind
def panel(pts,ids,rad):
    ind=counts(pts,rad)
    rows=[]
    ci=c.mi.values; inj=c.inj.values; spd=c.speeding.values; vru=c.vru.values; ksi=c.ksi.values
    out={k:np.zeros((len(pts),NM),dtype=np.int32) for k in ['all','inj','spd','vru','ksi']}
    for i,ix in enumerate(ind):
        if len(ix)==0: continue
        m=ci[ix]
        out['all'][i]=np.bincount(m,minlength=NM)
        out['inj'][i]=np.bincount(m,weights=inj[ix],minlength=NM)
        out['spd'][i]=np.bincount(m,weights=spd[ix],minlength=NM)
        out['vru'][i]=np.bincount(m,weights=vru[ix],minlength=NM)
        out['ksi'][i]=np.bincount(m,weights=ksi[ix],minlength=NM)
    return out
import pickle
res={}
for rad in [100,250]:
    ps=panel(s[['x','y']].values,s.site,rad); pc=panel(cells[['x','y']].values,None,rad)
    res[rad]=(ps,pc)
    print('rad',rad,'done')
pickle.dump({'sites':s,'cells':cells,'res':res,'NM':NM},open('did_panels.pkl','wb'))
