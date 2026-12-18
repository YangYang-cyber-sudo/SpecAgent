"""Descriptive TRAIN-only evidence; no estimator, chemical assignment or network."""
from html import escape
import numpy as np
from .common import Blocked,digest,write,read,sha
from specagent_v4.search import diagnostics as original_proxies


def describe(training):
    X=np.asarray(training.X,float);y=np.asarray(training.y,float);axis=np.asarray(training.axis,float)
    if X.ndim!=2 or y.shape!=(X.shape[0],) or axis.shape!=(X.shape[1],):raise Blocked('DIAGNOSTIC_SHAPE')
    n,p=X.shape;finite=np.isfinite(X);count=finite.sum(axis=0)
    means=np.divide(np.where(finite,X,0).sum(axis=0),count,out=np.zeros(p),where=count>0)
    variance=np.divide(np.where(finite,(X-means)**2,0).sum(axis=0),count,out=np.zeros(p),where=count>0)
    sd=np.sqrt(variance);valid_sd=sd[count>0];scale=max(float(np.max(valid_sd)) if len(valid_sd) else 0.,1.)
    constant=np.flatnonzero((count>0)&(sd<=1e-12*scale)).tolist()
    d=np.diff(axis);increasing=bool(np.all(d>0));decreasing=bool(np.all(d<0))
    target=y[np.isfinite(y)]
    distribution=dict(n_finite=len(target),nonfinite=int((~np.isfinite(y)).sum()))
    if len(target):distribution.update(mean=float(target.mean()),sd=float(target.std()),
        quantiles=np.quantile(target,[0,.25,.5,.75,1]).tolist(),unit=training.unit)
    duplicate_pairs=[];seen={}
    for i,row in enumerate(X):
        h=digest([float(v) if np.isfinite(v) else None for v in row])
        if h in seen:duplicate_pairs.append([seen[h],i])
        else:seen[h]=i
    quality=dict(nonfinite_X=int((~finite).sum()),nan_X=int(np.isnan(X).sum()),
        missing_entire_channels=np.flatnonzero(count==0).tolist(),constant_channel_indices=constant,
        duplicate_spectrum_pairs=len(duplicate_pairs),duplicate_ids=len(training.ids)-len(set(training.ids)),
        physical_grouping='NOT_ESTABLISHED_BY_THIS_DIAGNOSTIC')
    good=bool(finite.all() and len(target)==n and np.isfinite(axis).all() and (increasing or decreasing) and n>1 and p>2)
    segments=training.axis_segments
    proxies=original_proxies(training) if good and segments is None else None
    segment_proxies=None
    if good and segments is not None:
        from types import SimpleNamespace
        segment_proxies=[original_proxies(SimpleNamespace(X=X[:,a:b],axis=axis[a:b])) for a,b in segments]
    shape_similar=0;local_noise=None
    if good:
        centered=X-X.mean(axis=1,keepdims=True);norm=np.linalg.norm(centered,axis=1)
        # Identical all-pair criterion, bounded scratch memory for large data.
        for start in range(0,n,256):
            stop=min(start+256,n);den=norm[start:stop,None]*norm[None,:]
            cosine=np.divide(centered[start:stop]@centered.T,den,out=np.zeros((stop-start,n)),where=den>1e-24)
            shape_similar+=int(np.sum((cosine>=.99999)&(np.arange(n)[None,:]>np.arange(start,stop)[:,None])))
        # Dimensionless roughness, not an estimate of physical measurement noise.
        pieces=segments or ((0,p),)
        rough=np.concatenate([np.median(np.abs(np.diff(X[:,a:b],n=2,axis=1)),axis=0) for a,b in pieces])/max(float(np.median(np.std(X,axis=1))),1e-12)
        rough_indices=np.concatenate([np.arange(a+1,b-1) for a,b in pieces])
        local_noise=dict(global_median=float(np.median(rough)),p90=float(np.quantile(rough,.9)),
            highest_roughness_axis_indices=rough_indices[np.argsort(rough)[-min(5,len(rough)):]].tolist(),
            interpretation='SECOND_DIFFERENCE_ROUGHNESS_PROXY_NOT_IDENTIFIED_INSTRUMENT_NOISE')
    quality['high_similarity_shape_pairs']=shape_similar
    quality['similarity_warning']='Spectral similarity alone neither proves duplicate entities nor physical grouping.'
    med=float(np.median(valid_sd)) if len(valid_sd) else 0.
    mad=float(np.median(abs(valid_sd-med))) if len(valid_sd) else 0.
    quality['high_variability_band_indices']=np.flatnonzero(sd>med+6*max(mad,1e-12*scale)).tolist()
    finite_axis=axis[np.isfinite(axis)]
    axis_info=dict(channels=p,minimum=float(finite_axis.min()) if len(finite_axis) else None,
        maximum=float(finite_axis.max()) if len(finite_axis) else None,nonfinite=int((~np.isfinite(axis)).sum()),
        orientation='ASCENDING' if increasing else 'DESCENDING' if decreasing else 'NONMONOTONIC',
        unique=bool(len(np.unique(axis))==p),spacing_min=float(d.min()) if len(d) and np.isfinite(d).all() else None,
        spacing_max=float(d.max()) if len(d) and np.isfinite(d).all() else None,
        unit='SOURCE_AXIS_UNIT_NOT_NEWLY_INFERRED',order_preserved=True)
    if segments is not None:axis_info.update(segments=[list(s) for s in segments],gap_is_not_a_contiguous_spectral_interval=True)
    points=np.unique(np.linspace(0,p-1,min(p,81),dtype=int))
    overview=dict(axis=[float(v) if np.isfinite(v) else None for v in axis[points]],
        mean=[float(means[i]) if count[i] else None for i in points],sd=[float(sd[i]) if count[i] else None for i in points],source_channel_indices=points.tolist(),
        representation='AT_MOST_81_CHANNEL_SUMMARIES;NO_INDIVIDUAL_SPECTRA',band='MEAN_PLUS_MINUS_DESCRIPTIVE_SD_NOT_CI')
    hints=[]
    if proxies:
        f=proxies['features']
        hints=[dict(pipelines=['RAW'],evidence='legacy_proxy.features',reason='Always retain an unprocessed reference; diagnostic proxies do not establish improvement.'),
            dict(pipelines=['SNV','MSC_CENTERED_V1'],evidence='legacy_proxy.features.multiplicative_spread',value=f['multiplicative_spread'],
                reason='Between-spectrum scale variation can motivate testing scatter correction; it can also remove predictive signal.'),
            dict(pipelines=['SG0'],evidence='local_roughness',value=local_noise['global_median'],
                reason='Roughness can motivate bounded smoothing; spectral peaks can be smoothed away.'),
            dict(pipelines=['SG1_SNV','SNV_SG1'],evidence='legacy_proxy.features.slope_spread',value=f['slope_spread'],
                reason='Slope/offset variation motivates comparing registered derivative orders; differentiation may amplify noise.')]
    value=dict(schema='TRAIN_SCIENTIFIC_DIAGNOSTICS_V21',scope='CURRENT_SESSION_TRAIN_ONLY',
        supervised_scope='TARGET_SUMMARY_FROM_CURRENT_OUTER_TRAIN_ONLY;NEVER_OUTER_VALIDATION',
        n_samples=n,n_channels=p,p_over_n=float(p/max(n,1)),axis=axis_info,quality=quality,
        target_distribution=distribution,legacy_proxy=proxies,local_roughness=local_noise,overview=overview,
        preprocessing_hypotheses=hints,chemical_explanations='UNVERIFIED',
        difficulty_hints=['HIGH_DIMENSION_SMALL_SAMPLE_REQUIRES_FOLD_LOCAL_REGULARIZATION'] if p>n else [],
        no_estimator_fits=True,raw_spectra_exported=False,raw_targets_exported=False,
        training_value_sha=digest(dict(X=[[float(v) if np.isfinite(v) else None for v in row] for row in X],
            y=[float(v) if np.isfinite(v) else None for v in y],axis=[float(v) if np.isfinite(v) else None for v in axis])))
    # Bad input is reported, never repaired, normalized or silently passed to fit.
    value['ready_for_modeling']=good
    if segments is not None:
        value['segment_proxies']=segment_proxies
        value['legacy_proxy_status']='WITHHELD_GLOBAL_SECOND_DIFFERENCES_WOULD_CROSS_GAP'
    value['quality_review_required']=bool(constant or duplicate_pairs or shape_similar)
    return dict(summary=value,channel_summary=dict(axis=[float(v) if np.isfinite(v) else None for v in axis],
        mean=[float(means[i]) if count[i] else None for i in range(p)],
        sd=[float(sd[i]) if count[i] else None for i in range(p)],n_finite=count.tolist()),duplicate_row_indices=duplicate_pairs)


def overview_svg(summary):
    """Lightweight diagnostic chart, not a publication figure or chemistry plot."""
    if not summary['ready_for_modeling']:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="80"><text x="15" y="35">TRAIN QC failed: inspect diagnostic JSON; no replacement spectra plotted.</text></svg>'
    a=summary['overview'];x=np.asarray(a['axis'],float);mean=np.asarray(a['mean']);sd=np.asarray(a['sd'])
    if not np.isfinite(x).all():return '<svg xmlns="http://www.w3.org/2000/svg"><text x="10" y="20">Invalid axis; chart not rendered.</text></svg>'
    low=float(np.min(mean-sd));high=float(np.max(mean+sd));width=max(high-low,1e-12)
    def pts(values):return ' '.join('%.2f,%.2f'%(70+620*(v-x.min())/max(float(np.ptp(x)),1e-12),260-210*(w-low)/width) for v,w in zip(x,values))
    polygon=pts(mean+sd)+' '+' '.join(reversed(pts(mean-sd).split()))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="760" height="330" viewBox="0 0 760 330">'
        '<rect width="760" height="330" fill="white"/><text x="70" y="25" font-family="sans-serif" font-size="16">TRAIN ONLY: mean spectrum and descriptive SD</text>'
        '<path d="M70 45V260H700" fill="none" stroke="#333"/><polygon points="'+polygon+'" fill="#dbe9f4"/>'
        '<polyline points="'+pts(mean)+'" fill="none" stroke="#22648b" stroke-width="2"/>'
        '<text x="5" y="55" font-family="sans-serif" font-size="11">'+escape('%.3g'%high)+'</text>'
        '<text x="5" y="260" font-family="sans-serif" font-size="11">'+escape('%.3g'%low)+'</text>'
        '<text x="70" y="285" font-family="sans-serif" font-size="12">'+escape(str(float(x.min())))+'</text>'
        '<text x="650" y="285" font-family="sans-serif" font-size="12">'+escape(str(float(x.max())))+'</text>'
        '<text x="250" y="310" font-family="sans-serif" font-size="12">Source spectral coordinate; SD is not uncertainty of the mean</text></svg>')


def ensure_diagnostics(state):
    root=state.root/'diagnostics';path=root/'TRAIN_DIAGNOSTICS.json'
    if path.exists():return read(path)['summary']
    result=describe(state.engine.training)
    def action():
        root.mkdir();write(path,result)
        with (root/'TRAIN_OVERVIEW.svg').open('x',encoding='utf-8') as f:f.write(overview_svg(result['summary']))
        state.engine.emit('TRAIN_DIAGNOSTICS_COMPUTED',scope='CURRENT_SESSION_TRAIN_ONLY',sha256=sha(path),estimator_fits=0)
    state.transact('scientific_diagnostics',action)
    return result['summary']
