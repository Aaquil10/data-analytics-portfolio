import pandas as pd,numpy as np,pickle,matplotlib,matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
C=['#1f4e79','#c0504d','#4f8a3c','#7f7f7f']
R=pickle.load(open('did2_results.pkl','rb')); X=pickle.load(open('ml_extra.pkl','rb')); H=pickle.load(open('hot.pkl','rb'))
# Fig2: event study new
fig,ax=plt.subplots(2,2,figsize=(7.2,5),sharex=True)
for i,rad in enumerate([100,250]):
    for j,o in enumerate(['all','inj']):
        t=R[rad]['es'][o][['rel','Estimate','2.5%','97.5%']]; t=pd.concat([t,pd.DataFrame({'rel':[-1],'Estimate':[0],'2.5%':[0],'97.5%':[0]})]).sort_values('rel')
        a=ax[i,j]; a.axhline(0,color='k',lw=.6); a.axvline(-.5,color='gray',ls='--',lw=.7)
        a.errorbar(t.rel,(np.exp(t.Estimate)-1)*100,yerr=[(np.exp(t.Estimate)-np.exp(t['2.5%']))*100,(np.exp(t['97.5%'])-np.exp(t.Estimate))*100],fmt='o',ms=2.5,color=C[0],lw=.7)
        p=R[rad]['es'][o+'_pre'][2]; a.set_title(f'{"All" if o=="all" else "Injury"} crashes, {rad} m (pre-trend p{"<0.01" if p<0.01 else "=%.2f"%p})',fontsize=8)
        if j==0: a.set_ylabel('% difference vs. matched controls')
        if i==1: a.set_xlabel('Months relative to camera activation')
fig.tight_layout(); fig.savefig('fig2.png'); plt.close()
# Fig5 forest of robustness
rows=[]
for rad in [100,250]:
    r=R[rad]
    for o,ol in [('all','All crashes'),('inj','Injury crashes')]:
        rows+= [(f'{rad} m, {ol}',lab,v) for lab,v in [('Main (1:3 matched)',r['main'][o]),('1:1 matching',r['k1'][o]),('1:5 matching',r['k5'][o]),('Isolated sites only',r['iso'][o]),('First 6 months only',r['post6'][o]),('Placebo: activation 24 mo early',r['plc_time'][o])]]
fig,axs=plt.subplots(1,4,figsize=(7.4,3.6),sharey=True)
for ax,(panel) in zip(axs,[f'{rad} m, {ol}' for rad in [100,250] for ol in ['All crashes','Injury crashes']]):
    sub=[x for x in rows if x[0]==panel]
    for k,(_,lab,v) in enumerate(sub):
        ax.errorbar(v['pct'],-k,xerr=[[v['pct']-v['lo']],[v['hi']-v['pct']]],fmt='o',ms=3,color=C[1] if 'Placebo' in lab else C[0],lw=1)
    ax.axvline(0,color='k',lw=.6); ax.set_title(panel,fontsize=7.5); ax.set_yticks([-k for k in range(len(sub))]); ax.set_yticklabels([x[1] for x in sub],fontsize=6.5); ax.set_xlabel('% change',fontsize=7)
fig.tight_layout(); fig.savefig('fig5.png'); plt.close()
# Fig6 ML utility: capture, operating points, DCA
fig,ax=plt.subplots(1,3,figsize=(7.4,2.8))
fr,cum=X['curve']; ax[0].plot(fr*100,cum*100,color=C[0]); ax[0].plot([0,100],[0,100],'k:',lw=.7); ax[0].set_xlabel('% of crashes flagged (highest risk first)'); ax[0].set_ylabel('% of injury crashes captured'); ax[0].set_title('Capture curve',fontsize=8)
op=X['op']; ax[1].plot(op.recall*100,op.precision*100,'o-',color=C[1]); ax[1].axhline(25.2,ls='--',color='gray',lw=.8); ax[1].text(52,26,'prevalence 25.2%',fontsize=6.5); ax[1].set_xlabel('Recall (%)'); ax[1].set_ylabel('Precision (%)'); ax[1].set_title('Operating points',fontsize=8)
for _,r in op.iterrows(): ax[1].annotate(f'flag {r.flag_share*100:.0f}%',(r.recall*100,r.precision*100),textcoords='offset points',xytext=(0,5),fontsize=6)
th,nb=X['dca']; ax[2].plot(th,nb[:,0],color=C[0],label='Model'); ax[2].plot(th,nb[:,1],color=C[3],label='Flag all'); ax[2].axhline(0,color='k',lw=.6); ax[2].set_ylim(-.1,.25); ax[2].set_xlabel('Threshold probability'); ax[2].set_ylabel('Net benefit'); ax[2].set_title('Decision curve',fontsize=8); ax[2].legend(fontsize=6,frameon=False)
fig.tight_layout(); fig.savefig('fig6.png'); plt.close()
# Fig4 hotspot map-ish
mm=H[H.n_b>=30].copy(); k=int(len(mm)*.1)
tc=mm.nlargest(k,'n_b'); tr=mm.nlargest(k,'inj_rate_b')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1))
ax[0].scatter(mm.n_b,mm.inj_rate_b*100,s=5,alpha=.4,color=C[0]); ax[0].set_xscale('log'); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[0].set_xlabel('Crashes per 150 m cell, 2021–25'); ax[0].set_ylabel('Injury share (%)'); ax[0].set_title('Volume vs. severity (cells ≥30 crashes)',fontsize=8)
allc=H; ax[1].scatter(allc.cx*150/1000,allc.cy*150/1000,s=.6,color='#dddddd'); ax[1].scatter(tc.cx*150/1000,tc.cy*150/1000,s=12,color=C[0],label='Top 10% by crash count'); ax[1].scatter(tr.cx*150/1000,tr.cy*150/1000,s=12,color=C[1],marker='^',label='Top 10% by injury share'); ax[1].set_aspect('equal'); ax[1].legend(fontsize=6,frameon=False,loc='lower left'); ax[1].set_title('Where they fall (km)',fontsize=8)
fig.tight_layout(); fig.savefig('fig4.png'); plt.close()
for r in [100,250]: print(r,{k:round(v,1) if isinstance(v,float) else v for k,v in R[r]['bt'].items() if not isinstance(v,dict)}, {t:(round(v['pct'],1),round(v['lo'],1),round(v['hi'],1)) for t,v in R[r]['bt'].items() if isinstance(v,dict)})
