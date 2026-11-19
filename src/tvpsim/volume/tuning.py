"""Select a transport solver per grid axis using timed, equal-state GPU trials."""
import time
import numpy as np


def tune_transport(owner, repeats=2):
    o=owner;started=time.perf_counter();records={}
    original_algorithms=dict(o.algorithms)
    o.gl.copy(o.state,o.saved,o.n*40)
    sample_count=min(512,o.n)  # <= work capacity even on small grids
    sample=o.program('volume_tune_sample.comp')
    seed=o.program('volume_tune_seed.comp')
    h=.5*o.config.dt_max_s
    if o.config.verbose:
        print('Selecting GPU transport on this grid (setup-only; original state is restored).')
    try:
        for axis in o.active_axes:
            eligible=o.stencil.plan(h,axis).eligible
            modes=['cached_thomas']
            if eligible:modes.append('stencil')
            fallback,cap=o.fallback_algorithms[axis]
            if fallback=='cr':modes.append('cr')
            entries=[];reference=None
            for mode in modes:
                values=[];accepted=True;error=0.
                try:
                    for repeat in range(repeats+1):
                        o.gl.write(o.flag,np.zeros(1,np.uint32))
                        o.dispatch(seed,(o.n+127)//128)
                        o.dispatch(o.diffusivity_program,(o.n+127)//128)
                        o.gl.glFinish()
                        tick=time.perf_counter()
                        o.axis_transport(h,axis,mode=mode)
                        o.gl.glFinish()
                        duration=time.perf_counter()-tick
                        if repeat:values.append(duration)
                    if int(o.gl.read(o.flag,1,np.uint32)[0]):accepted=False
                    o.dispatch(sample,(sample_count+127)//128,sampleCount=sample_count)
                    result=o.gl.read(o.work,2*sample_count,np.float64).reshape(2,sample_count)
                    if mode=='cached_thomas':
                        if accepted:reference=result.copy()
                    elif reference is not None:
                        scale=np.maximum(np.abs(reference),np.array([[o.oxygen_scale],[1.]]))
                        error=float(np.max(np.abs(result-reference)/scale))
                        accepted=accepted and np.isfinite(error) and error<=max(1e-11,64.*o.config.gpu_linear_tolerance)
                    if mode!='cached_thomas' and reference is None:accepted=False
                    entries.append({'mode':mode,'seconds':values,'median_s':float(np.median(values)),
                                    'sample_scaled_difference':error,'accepted':bool(accepted)})
                except (RuntimeError,ValueError) as exc:
                    entries.append({'mode':mode,'accepted':False,'error':str(exc)})
            valid=[r for r in entries if r['accepted']]
            if not valid:raise RuntimeError(f'No GPU transport candidate passed setup checks on axis {"zyx"[axis]}: {entries}')
            selected=min(valid,key=lambda r:r['median_s'])['mode']
            capacity=128 if selected=='stencil' else (64 if selected=='cached_thomas' else cap)
            o.algorithms[axis]=(selected,capacity)
            records['zyx'[axis]]={'selected':selected,'candidates':entries}
            if o.config.verbose:
                winner=next(r for r in valid if r['mode']==selected)
                print(f'  {"zyx"[axis]}: {selected} | warmed directional half-step {winner["median_s"]*1000:.2f} ms')
        return {'scope':'actual grid/mask; deterministic nonuniform Z/T; setup-only',
                'repeats':repeats,'axes':records,'elapsed_s':time.perf_counter()-started,
                'original_state_restored':True,'sample_count_per_field':sample_count,
                'setup_readback_bytes':sum(len(v['candidates']) for v in records.values())*(16*sample_count+4)}
    except Exception:
        o.algorithms=original_algorithms
        raise
    finally:
        o.gl.copy(o.saved,o.state,o.n*40)
        o.gl.write(o.flag,np.zeros(1,np.uint32))
        # D must correspond to the physical state again, not the tuning seed.
        o.dispatch(o.diffusivity_program,(o.n+127)//128)
