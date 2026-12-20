r"""Paired fusion ablations. Does not edit multi_source_fusion.py or old results.

Nominal: original heterogeneous L0/V0/C0 streams, leave-one-out sets, and
single channels. Every sensor/channel is sampled at max(1, round(1/(rate_hz*dt))) ticks.
Requested rates that are not integer multiples of dt quantize upward:
17 Hz becomes 20 Hz (800 sends per 800 ticks), while the heterogeneous
L0+V0+C0 2+5+10 Hz set sends 80+200+400=680. Resource contrasts compare
offered sends, not bytes, information quality, or delivered counts.
`sent` counts offered messages; `delivered` counts arrivals by horizon.

Sensor profiles are synthetic quality/loss/delay settings, not hardware models.
Every comparator sees the same common target; channel packet losses and
measurement draws are independent. Common-mode bias and contamination are
separate stress tests, not nominal assumptions.
Run: python src/fusion_ablation.py --seeds 20 --outdir results/remediation
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import Network
from multi_source_fusion import (OrderedFusionFilter, SENSORS, DT, N_STEPS,
    SOURCES, T_START, advance_truth, omega_target, metrics_from_run)


def profile(rate, R_diag=None, loss=.10, base=.08, jitter=.024):
    return dict(rate_hz=float(rate), R_diag=list(R_diag if R_diag is not None else [.5**2,.5**2,.3**2,.3**2]),
                loss_rate=float(loss), delay_base=float(base), jitter=float(jitter))


def run_channels(seed, channels, mode='rewind', inject_bias=False, fault=None, n_steps=N_STEPS, dt=DT):
    """Run centralized queue over arbitrary named channels with explicit budgets.

    bias: shared logged position/velocity bias on all positions, not truth.
    fault: None or dict(name -> (start_k, end_k, outlier_scale, bias_xy)).
    mode='latest' mis-times all arrivals; mode='drop_c0_epochs' ignores named
    channels for its measurement update while still counting their delivered
    traffic (resource pessimism, separate from best-single comparator).
    """
    rngs = {s: np.random.default_rng(seed*211+1000+37*i) for i,s in enumerate(channels)}
    # Match common truth and initialization random streams to original run_fusion.
    rng_truth = np.random.default_rng(seed); rng_init = np.random.default_rng(seed+777)
    truth = np.zeros((n_steps+1,5)); truth[0] = [10.,-8.,11.5,6.,omega_target(0.)]
    for k in range(1,n_steps+1): advance_truth(truth,rng_truth,k,dt)
    x0 = truth[0]+rng_init.normal(0,[3.,3.,1.,1.,.1])
    nets = {s:Network(cfg['delay_base'],cfg['jitter'],cfg['loss_rate'],
             np.random.default_rng(seed*101+17+31*i)) for i,(s,cfg) in enumerate(channels.items())}
    Rm = {s:np.diag(cfg['R_diag']) for s,cfg in channels.items()}
    intervals = {s:max(1,int(round(1/(cfg['rate_hz']*dt)))) for s,cfg in channels.items()}
    est = OrderedFusionFilter(n_steps,dt,x0,mode if mode in ('rewind','latest') else 'rewind')
    hist=np.zeros((n_steps+1,5)); hist[0]=x0
    seq=0; sent={s:0 for s in channels}; delivered={s:0 for s in channels}
    shared_bias=np.zeros(4)
    if inject_bias: shared_bias[:2]=rng_truth.normal(0,.35,2)
    for k in range(1,n_steps+1):
        t=k*dt; est.predict(); arrivals=[]
        for s,cfg in channels.items():
            if k % intervals[s]: continue
            z=truth[k,:4]+rngs[s].normal(0,np.sqrt(np.asarray(cfg['R_diag'])))
            if inject_bias: z=z+shared_bias
            if fault and s in fault:
                a,b,scale,offset=fault[s]
                if a <= k <= b:
                    # bounded sensor outlier burst; translation contamination on vector only
                    z=z.copy();z[:2]+=offset*np.array([np.cos(.4*k),np.sin(.4*k)])
                    if scale>1: z=z + rngs[s].normal(0,scale*np.sqrt(np.asarray(cfg['R_diag'])))
            nets[s].send(s,'F0',z,t); sent[s]+=1
        # Receivers drain due queues every tick, including ticks with no new send.
        # This matches original run_fusion's independent per-channel Networks.
        for s,cfg in channels.items():
            for dtm,rcv,snd,ts,zz in nets[s].receive('F0',t):
                seq+=1; delivered[s]+=1
                if mode=='drop_c0_epochs' and s=='C0' and int((k-1)//20)%5==0:
                    continue  # deliberately blind 1s out of each 5s to coarse channel only
                arrivals.append(dict(seq=seq,sender=s,k_send=int(round(ts/dt)),z=np.asarray(zz).copy(),R=Rm[s],deliver_time=dtm))
        est.ingest(arrivals,k); hist[k]=est.x.copy()
    run=dict(truth=truth,hist={'fused':hist},n_steps=n_steps,dt=dt,t_start=T_START)
    met=metrics_from_run(run)['fused']
    met.update(sent=sent,delivered=delivered,replays=int(est.replays))
    return met


def summarize(rows, keys):
    out={}
    for key in keys:
        a=np.asarray([r[key] for r in rows],float)
        out[key]=dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,min=float(a.min()),max=float(a.max()))
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=20);ap.add_argument('--outdir',default='results/remediation');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    os.makedirs(args.outdir,exist_ok=True)
    if args.smoke:
        s=run_channels(42,dict((k,dict(v)) for k,v in SENSORS.items()),fault={'L0':(240,330,1.0,2.5)})
        print(s);return
    L0=dict(SENSORS['L0']);V0=dict(SENSORS['V0']);C0=dict(SENSORS['C0'])
    # Caveat: the 17 Hz label is a requested rate. Rounding makes all such
    # profiles run at 20 Hz (800 offered sends), versus 2+5+10 Hz fused total
    # 680 offers. C0like_17Hz keeps C0's R/loss/delay but is not budget-matched.
    # Also include a generic quality single stream to separate R from rate.
    configs={
      'fused_17Hz':dict(L0=L0,V0=V0,C0=C0),
      'no_L0_12Hz':dict(V0=V0,C0=C0),
      'no_V0_15Hz':dict(L0=L0,C0=C0),
      'no_C0_7Hz':dict(L0=L0,V0=V0),
      'single_L0_2Hz':dict(L0=L0),
      'single_V0_5Hz':dict(V0=V0),
      'single_C0_10Hz':dict(C0=C0),
      'single_C0like_17Hz':dict(C0=profile(17,R_diag=C0['R_diag'],loss=C0['loss_rate'],base=C0['delay_base'],jitter=C0['jitter'])),
      'single_generic_17Hz':dict(Generic=profile(17)),
      'single_L0like_17Hz':dict(L0like=profile(17,R_diag=L0['R_diag'],loss=L0['loss_rate'],base=L0['delay_base'],jitter=L0['jitter'])),
      'fused17_drop_C0_epochs':dict(L0=L0,V0=V0,C0=C0),
    }
    total=len(configs)
    # Diagnostics for chosen fault: C0 (most heavy position variance) bursts at k=240..340.
    # Earlier generic common bias is sampled from truth RNG; fixed nuisance distribution.
    rows=[];t0=time.time()
    for idx,(name,chs) in enumerate(configs.items()):
        for si in range(args.seeds):
            seed=42+si
            kw={}
            mode='rewind'
            if name=='fused17_drop_C0_epochs': mode='drop_c0_epochs'
            m=run_channels(seed,chs,mode=mode)
            rows.append(dict(scenario=name,seed=seed,**m))
        sub=[r for r in rows if r['scenario']==name]
        print('nominal',name,round(float(np.mean([r['pos_rmse'] for r in sub])),4),round(float(np.mean([r['vel_rmse'] for r in sub])),4),flush=True)
    # Robustness probes: shared calibration bias and two synthetic faults.
    # These diagnostic runs do not implement a robustification algorithm.
    # NOTE: probes use the same-R generic profile for single_C0like_17Hz
    # (loss/base/jitter defaults), unlike the full C0 profile in nominal rows.
    probes=[]
    # First test whether original impl itself produces same metrics on original run_fusion.
    for name,chs in [('fused_17Hz',dict(L0=L0,V0=V0,C0=C0)),('single_C0like_17Hz',dict(C0=profile(17,R_diag=C0['R_diag'])))]:
        for variant in ['nominal','latest','common_bias','C0_outlier','L0_poor_calibration']:
            for si in range(args.seeds):
                seed=42+si;kw=dict(channels=chs);mode='rewind'
                if variant=='latest': mode='latest'
                if variant=='common_bias': kw['inject_bias']=True
                if variant=='C0_outlier': kw['fault']={'C0':(240,340,1.0,2.5)}
                if variant=='L0_poor_calibration': kw['fault']={'L0':(1,800,1.0,5.0)}
                m=run_channels(seed,mode=mode,**kw)
                probes.append(dict(scenario=name,variant=variant,seed=seed,**m))
            sub=[r for r in probes if r['scenario']==name and r['variant']==variant]
            print('probe',name,variant,round(float(np.mean([r['pos_rmse'] for r in sub])),4),flush=True)
    result=dict(n_seeds=args.seeds,seeds=list(range(42,42+args.seeds)),
        nominal=dict(rows=rows,summary={name:summarize([r for r in rows if r['scenario']==name],['pos_rmse','vel_rmse','pos_p95','pos_max','replays']) for name in configs}),
        probes=dict(rows=probes,summary={f'{name}::{variant}':summarize([r for r in probes if r['scenario']==name and r['variant']==variant],['pos_rmse','vel_rmse','pos_p95','pos_max','replays']) for name in ['fused_17Hz','single_C0like_17Hz'] for variant in ['nominal','latest','common_bias','C0_outlier','L0_poor_calibration']}))
    with open(os.path.join(args.outdir,'fusion_ablation.json'),'w',encoding='utf-8') as fo: json.dump(result,fo,indent=2)
    print('elapsed',time.time()-t0)

if __name__=='__main__':main()
