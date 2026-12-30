import time, numpy as np, fastgrad as F, rse_adjoint as RA, rse_experiments_corrected as base
rng=np.random.default_rng(1); u=np.clip(0.5*rng.standard_normal(400),-2,2)
noise=base.tr_noise; S=30
t=time.time(); J,g=F.cost_grad(u,0.005,1,4,noise); t1=time.time()-t
t=time.time(); J2,g2=RA.full_cost_and_grad(u,0.005,1,4,base.h,noise); t2=time.time()-t
print('ensemble: J diff',abs(J-J2),'grad rel diff',np.linalg.norm(g-g2)/np.linalg.norm(g2),f'time fast {t1:.3f}s vs old {t2:.3f}s')
J,g=F.cost_grad(u,0.0,1,1,None); J2,g2=RA.full_cost_and_grad(u,0.0,1,1,base.h,None)
print('deterministic: J diff',abs(J-J2),'grad rel diff',np.linalg.norm(g-g2)/np.linalg.norm(g2))
# forward model agreement with base.prop_cfm4 on ensemble
inf=base.infid(*base.prop_cfm4(u[:200],u[200:],*noise))[0].mean()
print('forward vs base:',abs(F.cost_grad(u,0,1,1,noise,False)[0]-inf))
