import pandas as pd, numpy as np
c=pd.read_csv('/mnt/user-data/uploads/crashesClean.csv')
n0=len(c)
c=c.drop_duplicates().reset_index(drop=True); n_dup=n0-len(c)
fix_lon=(c.LONGITUDE>0).sum(); c.loc[c.LONGITUDE>0,'LONGITUDE']*=-1
fix_bike=(c.TOTAL_BICYCLES<0).sum(); c.loc[c.TOTAL_BICYCLES<0,'TOTAL_BICYCLES']=0
dt=pd.to_datetime(c.crash_datetime,utc=True).dt.tz_convert('America/New_York')
c['dt']=dt; c['date']=dt.dt.tz_localize(None).dt.normalize()
c['has_time']=(dt.dt.hour+dt.dt.minute+dt.dt.second>0)
c['hour']=np.where(c.has_time,dt.dt.hour,np.nan)
c['ksi']=((c.fatalities>0)|(c.majorinjuries>0)).astype(int)
c['inj']=(c.severity!='Property Damage Only').astype(int)
c['fatal']=(c.fatalities>0).astype(int)
c['vru']=((c.TOTAL_BICYCLES+c.TOTAL_PEDESTRIANS)>0).astype(int)
c['ym']=c.date.dt.to_period('M')
# local metric coordinates (m)
lat0=38.9; R=6371000
c['x']=np.radians(c.LONGITUDE+77.0)*R*np.cos(np.radians(lat0)); c['y']=np.radians(c.LATITUDE-lat0)*R
c['cell']=(np.floor(c.x/150).astype(int).astype(str)+'_'+np.floor(c.y/150).astype(int).astype(str))
# weather by date (available to 2024-12-31)
w=pd.read_csv('/mnt/user-data/uploads/crashes_weather_merged.csv',usecols=['date','temp','precip','snow','visibility'],low_memory=False).dropna(subset=['date'])
w['date']=pd.to_datetime(w.date); wd=w.groupby('date').agg(temp=('temp','first'),precip=('precip','first'),snow=('snow','first'),visibility=('visibility','first')).reset_index()
print('weather values consistent within date:',(w.groupby('date')[['temp','precip']].nunique().max()).to_dict())
c=c.merge(wd,on='date',how='left')
print('rows',len(c),'dups removed',n_dup,'lon fixed',fix_lon,'bike fixed',fix_bike)
print('rate inj',c.inj.mean().round(4),'ksi',c.ksi.mean().round(4),'fatal',c.fatal.mean().round(4))
print('ksi by yr'); print(c.groupby('year')[['ksi','inj']].mean().round(3).T)
print('weather missing share by year'); print(c.groupby('year').temp.apply(lambda s:s.isna().mean()).round(2).to_dict())
c.to_pickle('crashes_clean.pkl')
