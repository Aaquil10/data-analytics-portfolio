import requests,pandas as pd,io,sys,time
def pull(url,sel,where,out,page=50000,order=':id'):
    dfs=[];off=0
    while True:
        for k in range(5):
            try:
                r=requests.get(url,params={'$select':sel,'$where':where,'$order':order,'$limit':page,'$offset':off},timeout=180);r.raise_for_status();break
            except Exception as e: print('retry',e);time.sleep(5)
        df=pd.read_csv(io.StringIO(r.text),dtype=str)
        if not len(df):break
        dfs.append(df);off+=page;print(out,off,flush=True)
        if len(df)<page:break
    pd.concat(dfs).to_parquet(out)
which=sys.argv[1]
if which=='nyc':
    pull('https://data.cityofnewyork.us/resource/h9gi-nx95.csv',
     'collision_id,crash_date,crash_time,borough,latitude,longitude,number_of_persons_injured,number_of_persons_killed,number_of_pedestrians_injured,number_of_pedestrians_killed,number_of_cyclist_injured,number_of_cyclist_killed,number_of_motorist_injured,number_of_motorist_killed,contributing_factor_vehicle_1,contributing_factor_vehicle_2,vehicle_type_code1,vehicle_type_code2,vehicle_type_code_3,vehicle_type_code_4,vehicle_type_code_5',
     "crash_date>='2016-01-01T00:00:00'",'nyc.parquet',order='collision_id')
else:
    pull('https://data.cityofchicago.org/resource/85ca-t3if.csv',
     'crash_record_id,crash_date,posted_speed_limit,weather_condition,lighting_condition,first_crash_type,trafficway_type,prim_contributory_cause,num_units,injuries_total,injuries_fatal,injuries_incapacitating,injuries_non_incapacitating,injuries_reported_not_evident,beat_of_occurrence,latitude,longitude,crash_hour,crash_day_of_week,crash_month',
     "crash_date>='2016-01-01T00:00:00'",'chi.parquet',order='crash_record_id')
