"""Event-aligned D/2 - R - D/2 integration of the calibrated 3D model."""
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
import hashlib
import json
import time
from .. import __version__
import numpy as np
from .types import Solver3DConfig, Output3DConfig, Boundaries3D
from .output import SnapshotWriter,SCHEMA
from ..parameters import Material
from ..model import ConvergenceError


def calibrated_material(path=None):
    """Read a material JSON or a TVPSim calibration, defaulting to the bundled fit."""
    source = (files('tvpsim').joinpath('resources/reference_material.json')
              if path is None else Path(path))
    data = json.loads(source.read_text(encoding='utf-8-sig'))
    schema = data.get('schema', '')
    if schema != 'tvpsim.material/1' and not schema.startswith('tvpsim.ftir.calibration/'):
        raise ValueError('Expected a TVPSim material or FTIR calibration JSON')
    return Material(**data['material']).validate()


def _schedule_time_tolerance(light, end_s):
    """Roundoff envelope for cumulative frame edges and human-readable timing."""
    return max(1e-12, 8*np.finfo(float).eps
               * max(1., float(end_s), light.end_s) * len(light.edges_s))


def exposure_summary(light, simulation_end_s, *, light_stop_s=None):
    """Inspect a shutter setting without reading or changing any 4D light field.

    An earlier light_stop_s can interrupt a frame or rotation. Light ends at the
    input schedule end for later values or None. The last save time determines
    the simulation duration.
    """
    end = float(simulation_end_s)
    if not np.isfinite(end) or end < 0.:
        raise ValueError("simulation_end_s must be finite and nonnegative")
    requested = None if light_stop_s is None else float(light_stop_s)
    if requested is not None and (not np.isfinite(requested) or requested < 0.):
        raise ValueError("light_stop_s must be finite and nonnegative")
    stop = light.end_s if requested is None else min(light.end_s, requested)
    return {
        "source_light_end_s": light.end_s,
        "requested_light_stop_s": requested,
        "light_end_s": float(stop),
        "simulation_end_s": end,
        "simulated_light_schedule_duration_s": min(end, float(stop)),
        "dark_duration_s": max(0., end-float(stop)),
        "stop_reason": ("requested shutter" if requested is not None
                        and requested < light.end_s else "end of input schedule"),
    }


def _exposure_messages(summary, tolerance_s):
    """Format timing without inventing a dark interval from accumulated roundoff."""
    source = summary["source_light_end_s"]
    stop = summary["light_end_s"]
    end = summary["simulation_end_s"]
    lines = [
        f'Input light schedule ends at {source:g} s; projection off at '
        f'{stop:g} s ({summary["stop_reason"]}).'
    ]
    if summary["dark_duration_s"] > tolerance_s:
        lines.append(f'Dark polymerization: {stop:g} to {end:g} s '
                     f'({end-stop:g} s); all state variables continue evolving.')
    elif end < stop-tolerance_s:
        lines.append(f'Simulation ends at {end:g} s before projection stops; '
                     'request later SAVE_TIMES_S to simulate darkness.')
    else:
        lines.append(f'Simulation ends at projection shutoff ({end:g} s); '
                     'no dark interval requested.')
    return lines


def build_volume_schedule(light,output_times,dt_max,*,light_stop_s=None,dt_dark_max=None):
    """Hit saved times and light events without roundoff-sized phantom steps.

    Earlier shutter closure never stretches angular timing. A separate dark step
    is opt-in; there is no exposure averaging or skipped projected view. Explicit
    shutter times are hard events, even when close to an output time. Only the
    numerically coincident *source* edges are coalesced.
    """
    times=np.asarray(output_times,float)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(times<0) or np.any(np.diff(times)<=0):
        raise ValueError("output_times must be finite, nonnegative, nonempty and strictly increasing")
    if not np.isfinite(dt_max) or dt_max<=0:
        raise ValueError("dt_max must be finite and positive")
    if dt_dark_max is not None and (not np.isfinite(dt_dark_max) or dt_dark_max<=0):
        raise ValueError("dt_dark_max must be finite and positive")
    end=float(times[-1])
    exposure=exposure_summary(light,end,light_stop_s=light_stop_s)
    shutter=exposure["light_end_s"]
    tol=_schedule_time_tolerance(light,end)
    events=light.edges_s[(light.edges_s>0)&(light.edges_s<min(end,shutter))]
    # Outputs and the physical shutter are hard events; roundoff-sized source
    # edge differences do not replace or round the user-selected shutter.
    explicit_early_stop=light_stop_s is not None and float(light_stop_s)<light.end_s
    if 0<shutter<end and not explicit_early_stop:
        events=np.r_[events,shutter]
    hard=np.unique(np.r_[0.,times,shutter]
                   if 0<shutter<end and explicit_early_stop else np.r_[0.,times])
    knots=list(hard)
    for event in events:
        at=np.searchsorted(hard,event);nearby=hard[max(0,at-1):min(len(hard),at+1)]
        if event>tol and not np.any(np.abs(nearby-event)<=tol):
            knots.append(float(event))
    knots=np.unique(knots);ends=[];indices=[];saved={0.:0}
    for a,b in zip(knots[:-1],knots[1:]):
        middle=(a+b)*.5
        index=-1 if a>=shutter else light.at_index(min(middle,np.nextafter(shutter,-np.inf)))
        cap=float(dt_max if index>=0 or dt_dark_max is None else dt_dark_max)
        steps=max(1,int(np.ceil((b-a)/cap-1e-10)))
        ends.extend(np.linspace(a,b,steps+1)[1:]);indices.extend([index]*steps)
        saved[float(b)]=len(ends)
    return np.asarray(ends,float),np.asarray(indices,np.int64),np.asarray([saved[float(t)] for t in times],np.int64)


def estimate_3d_storage(grid,output):
    """Uncompressed output and lower device-state estimate, not a VRAM guarantee."""
    output.validate()
    return {'selected_output_bytes':grid.size*len(output.fields)*len(output.times_s)*np.dtype(output.dtype).itemsize,
            'gpu_stencil_max_base_bytes':120*grid.size+4096,
            'gpu_auto_peak_base_bytes':192*grid.size+4096,
            'gpu_cached_thomas_max_base_bytes':180*grid.size+4096,
            'gpu_pcr_base_bytes':108*grid.size+4096,
            'gpu_mixed_pcr_base_bytes':108*grid.size+4096,
            'gpu_thomas_base_bytes':132*grid.size+4096,
            'cpu_state_checkpoint_bytes':80*grid.size}


def simulate_3d(material,light,grid,*,config=None,boundaries=None,resin_mask=None,
                output=None,initial_state=None,provenance=None):
    """Simulate a prescribed local light sequence using the calibration chemistry.

    The solver advances the full state to each save time and stores only the
    selected fields. Light is zero after shutter closure or the last input
    frame. Integration continues through the last save time.
    initial_state accepts SI values in (z,y,x,5) or (voxel,5) order.
    Without initial_state, M/PI/Z come from Material and R/T from the config.
    An explicit initial_state takes precedence over uniform initialization.
    """
    started=time.perf_counter();material.validate();cfg=(config or Solver3DConfig()).validate()
    out=(output or Output3DConfig()).validate()
    bc=boundaries or Boundaries3D()
    if tuple(light.shape_zyx)!=grid.shape_zyx:raise ValueError('Light and grid shape mismatch')
    mask=np.ones(grid.shape_zyx,bool) if resin_mask is None else np.asarray(resin_mask,dtype=bool)
    if mask.shape!=grid.shape_zyx or not mask.any():raise ValueError('A nonempty full-resin mask matching the grid is required')
    state=None
    if initial_state is not None:
        state=np.asarray(initial_state,dtype=np.float64)
        if state.shape not in (grid.shape_zyx+(5,),(grid.size,5)):raise ValueError('initial_state must be (z,y,x,5) or (voxel,5)')
        state=np.ascontiguousarray(state.reshape(-1,5))
        if not np.isfinite(state).all() or np.any(state[:,:4]<0) or np.any(state[:,4]<=0) or np.any(state[:,0]>material.M0):
            raise ValueError('Initial concentrations must be nonnegative (M<=M0), and T positive and finite')
    elif cfg.backend=='cpu':state=np.tile([material.M0,material.PI0,material.Z0,cfg.initial_radical_concentration,cfg.initial_temperature_K],(grid.size,1))
    ends,indices,save_steps=build_volume_schedule(light,out.times_s,cfg.dt_max_s,light_stop_s=cfg.light_stop_s,dt_dark_max=cfg.dt_dark_max_s)
    exposure=exposure_summary(light,out.times_s[-1],light_stop_s=cfg.light_stop_s)
    provenance=json.loads(json.dumps(provenance or {},allow_nan=False))
    meta={'schema':SCHEMA,'package_version':__version__,'grid':asdict(grid),'coordinate_units':'m',
          'axis_order':'saved_time,z,y,x','material':asdict(material),'solver':asdict(cfg),
          'boundaries':asdict(bc),'output':dict(asdict(out),directory=str(out.directory) if out.directory is not None else None),
          'resin_voxels':int(mask.sum()),'optical_input':{'units':light.units,'factor_to_W_m2':light.factor_to_W_m2,
              'stored_frames':len(light.frames),'logical_frames':len(light.source_indices),
              'interpolated_logical_frames':light.interpolated_frame_count,
              'temporal_interpolation':'linear_in_optical_time; held over original exposure interval' if light.interpolated_frame_count else 'none',**exposure,
              'delivered_light_scale':cfg.light_scale,
              'delivered_light_scale_note':cfg.light_scale_note,
              'input_bundle_modified':False,'scale_application':'once at local source evaluation, including photobleaching and optical heating',
              'optics':'prescribed local field; no attenuation reapplied; no in-run refraction/bleaching feedback'},
          'provenance':provenance,
          'schedule_sha256':light.schedule_sha256(),
          'resin_mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),
          'time_order':'first order; backward Euler local steps and directional transport factorization'}
    writer=None;kernel=None;stream=None;source_wait_s=0.;snapshot_io_s=0.
    try:
        writer=SnapshotWriter(out,grid,meta)
        if writer.stage is not None:
            np.save(writer.stage/'resin_mask.npy',np.asarray(mask,np.uint8),allow_pickle=False)
            meta['resin_mask_file']='resin_mask.npy'
        if cfg.backend=='cpu':
            from .cpu import CPUVolumeKernel
            kernel=CPUVolumeKernel(state,mask,material,grid,cfg,bc)
        else:
            from .gpu import GPUVolumeKernel
            kernel=GPUVolumeKernel(state,mask,material,grid,cfg,bc)
        del state
        setup_s=time.perf_counter()-started
        if cfg.verbose:
            print(f'TVPSim {__version__} | {kernel.info["engine"]} | {grid.shape_zyx} | {mask.sum():,} resin voxels')
            if 'renderer' in kernel.info:print('Renderer:',kernel.info['renderer'])
            print(f'{len(ends):,} planned steps, {len(out.times_s)} snapshots: {", ".join(out.fields)}; output {writer.bytes_needed/2**20:.2f} MiB')
            print(f'Delivered-light multiplier: {cfg.light_scale:g}')
            if cfg.light_scale_note:
                print('Light scale note:', cfg.light_scale_note)
            for message in _exposure_messages(exposure,_schedule_time_tolerance(light,out.times_s[-1])):
                print(message)
            if cfg.backend=='gpu':print('Transport:',kernel.info.get('transport'))
        from .streaming import FrameStream
        stream=FrameStream(light,indices,cfg.light_prefetch_frames if cfg.backend=='gpu' else 0)
        failed_attempts=0;extra_steps=0;accepted_steps=0;oi=0;pos=0;worst=0.;retry_records=[]
        if save_steps[0]==0:
            writer.write(0,kernel.snapshot(out.fields,out.dtype));oi=1
        # Chunk ends are bounded by selected snapshots; only a four-byte GPU
        # convergence status is read between chunks, never full concentrations.
        while pos<len(ends):
            last=min(len(ends),pos+cfg.check_every_steps)
            if oi<len(save_steps):last=min(last,int(save_steps[oi]))
            kernel.checkpoint();success=False
            for attempt in range(cfg.retry_halvings+1):
                if attempt:kernel.restore()
                parts=2**attempt
                for si in range(pos,last):
                    a=0. if si==0 else ends[si-1];h=(ends[si]-a)/parts
                    frame_start=time.perf_counter()
                    frame=stream.get(si)
                    source_wait_s+=time.perf_counter()-frame_start
                    for _ in range(parts):kernel.step(float(h),frame,light.factor_to_W_m2*cfg.light_scale)
                failure=kernel.status()
                if not failure:
                    accepted_steps+=(last-pos)*parts;extra_steps+=(last-pos)*(parts-1);success=True
                    if attempt:retry_records.append({'start_s':float(0. if pos==0 else ends[pos-1]),'end_s':float(ends[last-1]),'halvings':attempt})
                    break
                failed_attempts+=1
            if not success:
                raise ConvergenceError(f'3D reaction/transport acceptance failed in chunk ending at {ends[last-1]:g} s, voxel {failure-1}; decrease dt_max_s or inspect physical inputs. No failed state has been saved.')
            worst=max(worst,getattr(kernel,'worst',0.))
            pos=last
            if oi<len(save_steps) and pos==save_steps[oi]:
                output_start=time.perf_counter()
                writer.write(oi,kernel.snapshot(out.fields,out.dtype));oi+=1
                snapshot_io_s+=time.perf_counter()-output_start
                if cfg.verbose:print(f't = {ends[pos-1]:.6g} s | snapshot {oi}/{len(out.times_s)} | elapsed {time.perf_counter()-started:.2f} s')
        profile=kernel.profile_summary() if hasattr(kernel,'profile_summary') else {}
        diagnostics={**kernel.info,'stage_profile':profile,'planned_steps':len(ends),'accepted_steps':accepted_steps,'refinement_extra_steps':extra_steps,
                     'failed_chunk_attempts':failed_attempts,'retry_chunks':retry_records,'status_checkpoint_count':kernel.copies,
                     'setup_s':setup_s,'elapsed_s':time.perf_counter()-started,'selected_output_bytes':writer.bytes_needed,
                     'light_source_wait_s':source_wait_s,'snapshot_readback_write_s':snapshot_io_s,
                     'light_prefetch_frames':cfg.light_prefetch_frames if cfg.backend=='gpu' else 0,
                     'actual_final_time_s':float(out.times_s[-1]),'output_schedule_exact':True}
        if cfg.backend=='cpu':diagnostics['max_accepted_reaction_residual']=worst
        else:diagnostics.update(gpu_upload_bytes=kernel.upload_bytes,gpu_readback_bytes=kernel.readback_bytes,gpu_dispatches=kernel.dispatches)
        if cfg.verbose and profile:print('Stage timings:',profile)
        result=writer.finish(diagnostics,material)
        result.resin_mask=mask
        return result
    except Exception as exc:
        if writer is not None:writer.abort(exc)
        raise
    finally:
        if stream is not None:stream.close()
        if kernel is not None:kernel.close()
