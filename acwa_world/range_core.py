"""Trainable range readout consumed by the common causal state, not an independent memory system."""
import numpy as np

METHODS=('median','geometry','av_ridge','av_mlp','ema','state')
def estimate(features,innovation,previous,dt_s,weights):
    if features is None:return {k:None for k in METHODS},{}
    x=np.asarray(features);bounds=weights['log_range_bounds'];d={'median':weights['median_log']}
    for name in ['geometry','av_ridge']:
        m,sd,b=map(np.asarray,weights[name]);d[name]=float(np.r_[(x[:len(m)]-m)/sd,1.]@b)
    m=weights['av_mlp'];z=(x-np.asarray(m['mu']))/np.asarray(m['sd']);theta=np.asarray(m['theta'])
    d['av_mlp']=float(np.tanh(z@theta[:80].reshape(10,8)+theta[80:88])@theta[88:96]+theta[96])
    d={k:float(np.clip(v,*bounds)) for k,v in d.items()};now=d['av_ridge'];sigma=weights['sigma_train_loso']
    if previous and dt_s is not None and 0<dt_s<=2:
        d['ema']=.5*now+.5*previous['ema'];innov=abs(now-previous['mean']);var=previous['var']+sigma**2*(.25*dt_s/.5+(innovation/18)**2)
        var+=max(0,innov**2-4*sigma**2);gain=var/(var+sigma**2);d['state']=previous['mean']+gain*(now-previous['mean']);var=(1-gain)*var
    else:d['ema']=d['state']=now;var=sigma**2
    return {k:float(np.exp(v)) for k,v in d.items()},dict(ema=d['ema'],mean=d['state'],var=var)
