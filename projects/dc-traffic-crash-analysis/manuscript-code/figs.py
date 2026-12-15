import pandas as pd,numpy as np,pickle,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
C=['#1f4e79','#c0504d','#4f8a3c','#7f7f7f']
c=pd.read_pickle('crashes_clean.pkl'); R=pickle.load(open('did_results.pkl','rb')); M=pickle.load(open('ml_results.pkl','rb')); H=pickle.load(open('hot.pkl','rb'))
# Fig1 coding break
g=c.groupby(c.date.dt.to_period('Q')).agg(inj=('inj','mean'),ksi=('ksi','mean')); x=g.index.to_timestamp()
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
ax[0].plot(x,g.inj*100,color=C[0]); ax[0].set_title('Any injury or fatal crash (%)'); 
ax[1].plot(x,g.ksi*100,color=C[1]); ax[1].set_title('Major injury or fatal crash (%)')
for a in ax: a.axvline(pd.Timestamp('2016-01-01'),ls='--',color='k',lw=.8); a.set_ylim(bottom=0); a.set_xlabel('Quarter')
ax[0].text(pd.Timestamp('2016-04-01'),3,'analysis window\nstarts 2016',fontsize=7)
fig.tight_layout(); fig.savefig('fig1.png'); plt.close()
# Fig2 event study
fig,ax=plt.subplots(2,2,figsize=(7.2,5),sharex=True)
for i,rad in enumerate([100,250]):
    for j,o in enumerate(['all','inj']):
        t=R[rad]['es'][o].copy(); 
        col=[k for k in t.columns if k.lower().startswith('coef')][0] if False else 'Estimate'
        t=t.sort_values('rel'); ref=pd.DataFrame({'rel':[-1],'Estimate':[0],'2.5%':[0],'97.5%':[0]})
        t=pd.concat([t[['rel','Estimate','2.5%','97.5%']],ref]).sort_values('rel')
        a=ax[i,j]; a.axhline(0,color='k',lw=.6); a.axvline(-.5,color='gray',ls='--',lw=.7)
        a.errorbar(t.rel,(np.exp(t.Estimate)-1)*100,yerr=[(np.exp(t.Estimate)-np.exp(t['2.5%']))*100,(np.exp(t['97.5%'])-np.exp(t.Estimate))*100],fmt='o',ms=2.5,color=C[0],lw=.7)
        p=R[rad]['es'][o+'_pretest'][2]; a.set_title(f'{"All" if o=="all" else "Injury"} crashes, {rad} m (pre-trend p{"<0.01" if p<0.01 else "=%.2f"%p})',fontsize=8)
        if j==0: a.set_ylabel('% difference vs. matched controls')
        if i==1: a.set_xlabel('Months relative to camera activation')
fig.tight_layout(); fig.savefig('fig2.png'); plt.close()
# Fig3 performance + calibration + SHAP
res=M['res']; m=res[(res.setup.str.startswith('main'))&(res.target=='inj')]
fig,ax=plt.subplots(1,3,figsize=(7.4,2.9))
ax[0].barh(m.model,m.prauc,xerr=[m.prauc-m.pr_lo,m.pr_hi-m.prauc],color=C[0],height=.55); ax[0].axvline(m.prev.iat[0],color=C[1],ls='--',lw=.8); ax[0].set_xlim(.2,.55); ax[0].set_title('PR-AUC (any injury)',fontsize=8); ax[0].text(.26,-.45,'prevalence',color=C[1],fontsize=6.5)
for mn,(fy,fp) in M['cal'].items(): ax[1].plot(fp,fy,marker='o',ms=2,lw=.8,label=mn)
ax[1].plot([0,.8],[0,.8],'k:',lw=.7); ax[1].set_xlabel('Predicted'); ax[1].set_ylabel('Observed'); ax[1].set_title('Calibration (test)',fontsize=8); ax[1].legend(fontsize=5.5,frameon=False)
imp=M['imp'].sort_values(); lab={'TOTAL_PEDESTRIANS':'Pedestrians involved','TOTAL_VEHICLES':'Vehicles involved','TOTAL_BICYCLES':'Cyclists involved','cell_rate':'Prior injury rate (cell)','cell_n':'Prior crash count (cell)','off':'Off-intersection','ward':'Ward','month':'Month','wd':'Weekday','speeding':'Speeding flag','impaired':'Impaired flag'}
ax[2].barh([lab[k] for k in imp.index],imp.values,color=C[2],height=.6); ax[2].set_title('Mean |SHAP| (CatBoost)',fontsize=8); ax[2].tick_params(axis='y',labelsize=6.5)
fig.tight_layout(); fig.savefig('fig3.png'); plt.close()
# Fig4 hotspots
mm=H[H.n_b>=30]; fig,ax=plt.subplots(1,2,figsize=(7.2,3))
ax[0].scatter(mm.n_b,mm.inj_rate_b*100,s=5,alpha=.4,color=C[0]); ax[0].set_xscale('log'); ax[0].set_xlabel('Crashes per 150 m cell, 2021–25'); ax[0].set_ylabel('Injury share (%)'); ax[0].set_title('Volume vs. severity (cells ≥30 crashes)',fontsize=8)
bb=H[(H.n_a>=30)&(H.n_b>=30)]; ax[1].scatter(bb.n_a,bb.n_b,s=5,alpha=.4,color=C[2]); mx=bb[['n_a','n_b']].max().max(); ax[1].plot([0,mx],[0,mx],'k:',lw=.7); ax[1].set_xlabel('Crashes 2016–20'); ax[1].set_ylabel('Crashes 2021–25'); ax[1].set_title('Persistence of crash volume',fontsize=8)
fig.tight_layout(); fig.savefig('fig4.png'); plt.close()
print(R[100]['es']['all'].columns.tolist())
