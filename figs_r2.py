import json, numpy as np, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':12,'axes.labelsize':14,'legend.fontsize':10.5,
 'xtick.labelsize':11,'ytick.labelsize':11,'savefig.dpi':300,'savefig.bbox':'tight','mathtext.fontset':'cm',
 'axes.grid':True,'grid.alpha':0.5,'grid.linestyle':'--'})
COL=dict(A='tab:red',D='tab:purple',B='tab:green',C='tab:blue')
LAB=dict(A='noise-blind ($\\lambda=0$)',D='ensemble robust GRAPE',B='isotropic ($l_y=1$)',C='anisotropic ($l_y=4$)')
what=sys.argv[1:]
if 'guess' in what:
    r=json.load(open('out_r2/guess.json'))['runs']
    sc=[x for x in r if x['kind']=='sincos']; rd=[x for x in r if x['kind']=='random']
    fig,ax=plt.subplots(1,2,figsize=(13,4.8))
    x=[s['rms0'] for s in sc]
    for nm in ['A','D','B','C']:
        ax[0].plot(x,[s[nm]['mean'] for s in sc],'o-',color=COL[nm],lw=2,ms=6,label=LAB[nm])
        ax[0].scatter([s['rms0'] for s in rd],[s[nm]['mean'] for s in rd],marker='x',s=30,color=COL[nm],alpha=.6)
    ax[0].axvline(0.5/np.sqrt(2),color='k',ls=':',lw=1.5)
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('rms amplitude of the initial guess'); ax[0].set_ylabel('mean validation infidelity')
    ax[0].set_title('(a)'); ax[0].legend(loc='upper left')
    ax[1].plot(x,[s['ratio_mean_AC'] for s in sc],'o-',color='k',lw=2,ms=6,label='mean (sinusoidal guess)')
    ax[1].plot(x,[s['ratio_wc_AC'] for s in sc],'s--',color='gray',lw=2,ms=6,label='worst case (sinusoidal guess)')
    ax[1].scatter([s['rms0'] for s in rd],[s['ratio_mean_AC'] for s in rd],marker='x',s=40,color='k',label='mean (random smooth guesses)')
    ax[1].axvline(0.5/np.sqrt(2),color='k',ls=':',lw=1.5); ax[1].axhline(1,color='k',lw=0.8)
    ax[1].set_xscale('log'); ax[1].set_xlabel('rms amplitude of the initial guess')
    ax[1].set_ylabel('noise-blind / anisotropic infidelity'); ax[1].set_title('(b)'); ax[1].legend(loc='upper left')
    plt.savefig('out_r2/figure_r2_initial_guess.png'); plt.close(); print('guess fig')
if 'aniso' in what:
    r=json.load(open('out_r2/aniso.json')); lys=r['lys']
    cm=plt.cm.viridis(np.linspace(0,0.9,len(r['lams'])))
    for key,fn,yl in [('mean','figure10a_anisotropy_infidelity','mean gate infidelity'),('Jn','figure10b_anisotropy_noise',r'geometric noise cost $J_{\mathrm{noise}}$')]:
        plt.figure(figsize=(7,4.6))
        for c,l in zip(cm,r['lams']):
            v=r[key][str(l)]; plt.plot(lys,v,'o-',color=c,lw=2,ms=7,label=f'$\\lambda={l:g}$')
            if key=='mean': i=int(np.argmin(v)); plt.plot(lys[i],v[i],'*',color=c,ms=16,mec='k')
        plt.xscale('log',base=2); plt.xlabel(r'anisotropy weight $l_y$'); plt.ylabel(yl); plt.legend(fontsize=9.5)
        if key=='mean': plt.axvline(4,color='k',ls=':',lw=1.5)
        plt.savefig(f'out_r2/{fn}.png'); plt.close()
    print('aniso figs')
if 'ens' in what:
    fig,ax=plt.subplots(1,2,figsize=(13,5.4)); fig.subplots_adjust(wspace=0.32,bottom=0.30)
    ref={'M':dict(A=1.46e-2,C=2.45e-3),'Z':dict(A=4.92e-3,C=5.32e-3)}
    for k,(s,ttl) in enumerate([('M','(a) control-coupled noise'),('Z','(b) additive dephasing')]):
        r=json.load(open(f'out_r2/ensemble_{s}.json'))['runs']
        Ks=sorted(set(x['K'] for x in r))
        for it,mk,col in [(300,'o','tab:orange'),(1000,'s','tab:purple'),(3000,'^','k')]:
            m=[np.mean([x['mean'] for x in r if x['K']==K and x['iters']==it]) for K in Ks]
            lo=[np.min([x['mean'] for x in r if x['K']==K and x['iters']==it]) for K in Ks]
            hi=[np.max([x['mean'] for x in r if x['K']==K and x['iters']==it]) for K in Ks]
            tr=[np.mean([x['train_final'] for x in r if x['K']==K and x['iters']==it]) for K in Ks]
            ax[k].errorbar(Ks,m,yerr=[np.array(m)-lo,np.array(hi)-m],fmt=mk+'-',color=col,lw=2,ms=7,capsize=4,label=f'validation, {it} iterations')
            ax[k].plot(Ks,tr,mk+':',color=col,lw=1.3,ms=5,alpha=.7,label=f'training, {it} iterations')
        ax[k].axhline(ref[s]['A'],color='tab:red',lw=1.8,ls='--',label='noise-blind (Table 1)' if s=='M' else 'noise-blind')
        ax[k].axhline(ref[s]['C'],color='tab:blue',lw=1.8,ls='--',label='anisotropic penalty')
        ax[k].set_xscale('log'); ax[k].set_yscale('log'); ax[k].set_xlabel('number of training realizations $K$')
        ax[k].set_ylabel('mean infidelity'); ax[k].set_title(ttl)
    h_,l_=ax[0].get_legend_handles_labels(); l_=[x.replace(' (Table 1)','') for x in l_]
    fig.legend(h_,l_,loc='lower center',ncol=4,fontsize=10,frameon=True,bbox_to_anchor=(0.5,0.0))
    plt.savefig('out_r2/figure_r2_ensemble_convergence.png',bbox_inches='tight'); plt.close(); print('ens fig')
