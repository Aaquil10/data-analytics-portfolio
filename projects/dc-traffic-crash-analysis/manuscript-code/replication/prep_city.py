import pandas as pd,numpy as np
def num(s): return pd.to_numeric(s,errors='coerce')
def nyc():
    d=pd.read_parquet('nyc.parquet').drop_duplicates('collision_id')
    d['date']=pd.to_datetime(d.crash_date).dt.tz_localize(None); d['year']=d.date.dt.year
    t=d.crash_time.str.split(':',expand=True); d['hour']=num(t[0]); d['has_time']=(d.crash_time!='0:00')&d.crash_time.notna()
    for c in ['number_of_persons_injured','number_of_persons_killed','number_of_pedestrians_injured','number_of_pedestrians_killed','number_of_cyclist_injured','number_of_cyclist_killed']: d[c]=num(d[c]).fillna(0)
    d['inj']=((d.number_of_persons_injured+d.number_of_persons_killed)>0).astype(int)
    d['ksi']=(d.number_of_persons_killed>0).astype(int)   # NYC file has no 'major injury' level: fatal only
    d['vru']=((d.number_of_pedestrians_injured+d.number_of_pedestrians_killed+d.number_of_cyclist_injured+d.number_of_cyclist_killed)>0).astype(int)
    d['ped']=((d.number_of_pedestrians_injured+d.number_of_pedestrians_killed)>0).astype(int)
    d['veh']=d[['vehicle_type_code1','vehicle_type_code2','vehicle_type_code_3','vehicle_type_code_4','vehicle_type_code_5']].notna().sum(1)
    d['speed']=((d.contributing_factor_vehicle_1=='Unsafe Speed')|(d.contributing_factor_vehicle_2=='Unsafe Speed')).astype(int)
    vt=d[['vehicle_type_code1','vehicle_type_code2','vehicle_type_code_3','vehicle_type_code_4','vehicle_type_code_5']].fillna('').apply(lambda s:s.str.lower())
    tw=vt.apply(lambda s:s.str.contains('bike|bicycle|motorcycle|moped|scooter|e-bik|ebik|minibike',regex=True))
    d['twowheel']=tw.any(axis=1).astype(int)
    d['heavy']=vt.apply(lambda s:s.str.contains('truck|bus|tractor|dump|trailer|box',regex=True)).any(axis=1).astype(int)
    cf=d[['contributing_factor_vehicle_1','contributing_factor_vehicle_2']].fillna('').apply(lambda s:s.str.lower())
    d['alcohol']=cf.apply(lambda s:s.str.contains('alcohol|drugs')).any(axis=1).astype(int)
    d['area']=d.borough.fillna('UNKNOWN')
    d['lat']=num(d.latitude); d['lon']=num(d.longitude)
    lat0,lon0=40.73,-73.95
    return d,lat0,lon0
def chi():
    d=pd.read_parquet('chi.parquet').drop_duplicates('crash_record_id')
    d['date']=pd.to_datetime(d.crash_date).dt.tz_localize(None); d['year']=d.date.dt.year
    d['hour']=num(d.crash_hour); d['has_time']=d.hour.notna()
    for c in ['injuries_total','injuries_fatal','injuries_incapacitating','num_units']: d[c]=num(d[c]).fillna(0)
    d['inj']=(d.injuries_total>0).astype(int); d['ksi']=((d.injuries_fatal+d.injuries_incapacitating)>0).astype(int)
    d['vru']=d.first_crash_type.isin(['PEDESTRIAN','PEDALCYCLIST']).astype(int); d['ped']=(d.first_crash_type=='PEDESTRIAN').astype(int)
    d['veh']=d.num_units; d['speed']=d.prim_contributory_cause.fillna('').str.contains('SPEED|FAILING TO REDUCE').astype(int)
    d['area']=d.beat_of_occurrence.fillna('0').str[:2]  # first two digits = police district
    d['lat']=num(d.latitude); d['lon']=num(d.longitude)
    return d,41.85,-87.68
def dc():
    d=pd.read_pickle('../crashes_clean.pkl').copy()
    d['date']=pd.to_datetime(d.date); d['veh']=d.TOTAL_VEHICLES; d['ped']=(d.TOTAL_PEDESTRIANS>0).astype(int)
    d['speed']=d.speeding.astype(int); d['area']=d.WARD.fillna('NA').astype(str)
    d['lat']=d.LATITUDE; d['lon']=d.LONGITUDE; d['has_time']=d.has_time.astype(bool)
    return d,38.9,-77.03
