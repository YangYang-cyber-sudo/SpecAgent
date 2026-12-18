"""Conservative, development-only M5 applicability screen; not validation."""
import csv,hashlib,io,zipfile
import numpy as np
from .common import ROOT,sha,read,key,within,digest
from .corn_axis import ARCHIVE_SHA,CSV_SHA

def training():
    p=ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip'
    if sha(p)!=ARCHIVE_SHA:raise ValueError('TRAIN_ARCHIVE_DRIFT')
    with zipfile.ZipFile(p) as z: raw=z.read('data/corn_m5_approved_train.csv')
    if hashlib.sha256(raw).hexdigest().upper()!=CSV_SHA:raise ValueError('TRAIN_CSV_DRIFT')
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))));cols=['nm_'+str(float(x)) for x in np.arange(1100.,2500.,2.)]
    X=np.array([[float(r[c]) for c in cols] for r in rows]);ys={t:np.array([float(r[t.capitalize()]) for r in rows]) for t in ('moisture','protein','oil','starch')}
    if X.shape!=(64,700) or not np.isfinite(X).all() or any(not np.isfinite(y).all() for y in ys.values()):raise ValueError('TRAIN_DATA_INVALID')
    return X,ys

def training_spectra():
    """Verify the archive and select only ID and channel columns for parsing."""
    p=ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip'
    if sha(p)!=ARCHIVE_SHA:raise ValueError('TRAIN_ARCHIVE_DRIFT')
    cols=['nm_'+str(float(x)) for x in np.arange(1100.,2500.,2.)]
    with zipfile.ZipFile(p) as z:
        with z.open('data/corn_m5_approved_train.csv') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1048576),b''):h.update(block)
        if h.hexdigest().upper()!=CSV_SHA:raise ValueError('TRAIN_CSV_DRIFT')
        with z.open('data/corn_m5_approved_train.csv') as f:
            frame=np.genfromtxt(f,delimiter=',',names=True,dtype=None,encoding='utf-8-sig',deletechars='',usecols=['sample_id']+cols)
    ids=np.atleast_1d(frame['sample_id']).tolist()
    if len(ids)!=64 or len(set(ids))!=64 or any(not isinstance(x,str) or not x.strip() for x in ids):raise ValueError('TRAIN_IDENTITIES_INVALID')
    X=np.column_stack([frame[c].astype(float) for c in cols])
    if X.shape!=(64,700) or not np.isfinite(X).all():raise ValueError('TRAIN_DATA_INVALID')
    return X,ids

def screen(X, reference=None, *, reference_metadata=None, preprocessed_pair=None):
    default_reference=reference is None
    X=np.asarray(X,float);train=training_spectra()[0] if default_reference else np.asarray(reference,float)
    if X.ndim!=2 or X.shape[1]!=700 or not np.isfinite(X).all():raise ValueError('NONFINITE_OR_SPECTRUM_SHAPE')
    if train.ndim!=2 or train.shape[1]!=700 or len(train)<3 or not np.isfinite(train).all():raise ValueError('TRAIN_REFERENCE_INVALID')
    if np.any(np.std(X,axis=1,ddof=1)<=1e-12):raise ValueError('CONSTANT_SPECTRUM')
    if np.any(np.std(train,axis=1,ddof=1)<=1e-12):raise ValueError('TRAIN_REFERENCE_CONSTANT')
    def snv(a):return (a-a.mean(axis=1,keepdims=True))/a.std(axis=1,ddof=1,keepdims=True)
    results=[]
    spaces=[('raw',train,X),('snv',snv(train),snv(X))]
    if preprocessed_pair is not None:
        a,q=(np.asarray(v,float) for v in preprocessed_pair)
        if a.ndim!=2 or q.ndim!=2 or a.shape[0]!=len(train) or q.shape[0]!=len(X) or a.shape[1]!=q.shape[1] or not np.isfinite(a).all() or not np.isfinite(q).all():raise ValueError('PREPROCESSED_REFERENCE_INVALID')
        spaces.append(('model_preprocessed',a,q))
    for label,a,q in spaces:
        # The limit is fixed before seeing the query; cap peak memory for 468 references.
        loo=[]
        for i in range(0,len(a),16):
            d=np.sqrt(np.mean((a[i:i+16,None,:]-a[None,:,:])**2,axis=2))
            d[np.arange(len(d)),i+np.arange(len(d))]=np.inf;loo.extend(d.min(axis=1))
        limit=float(np.max(loo));nearest=np.concatenate([np.sqrt(np.mean((q[i:i+16,None,:]-a[None,:,:])**2,axis=2)).min(axis=1) for i in range(0,len(q),16)])
        if not np.isfinite(limit) or limit<=0:raise ValueError('REFERENCE_DISTANCE_DEGENERATE')
        results.append(dict(space=label,threshold=limit,nearest=nearest.tolist(),in_range=bool(np.all(nearest<=limit))))
    provenance=reference_metadata or ({'reference':'64_APPROVED_M5_DEVELOPMENT_TRAIN','source_sha256':CSV_SHA} if default_reference else {'reference':'CALLER_PROVIDED_UNVERIFIED_REFERENCE','source_sha256':'UNKNOWN'})
    return dict(status='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS' if all(x['in_range'] for x in results) else 'STATISTICAL_OUT_OF_DOMAIN',checks=results,reference=provenance['reference'],source_sha256=provenance['source_sha256'],method='MAX_LEAVE_ONE_OUT_NEAREST_RMS',limitations='Heuristic, not a confidence interval or proof of applicability; independent validation required.')

def output_screen(values,target,*,require_verified=False):
    """Check intrinsic invalidity; no approved target ranges are available."""
    values=np.asarray(values,float)
    if target not in ('moisture','protein','oil','starch'):raise ValueError('TARGET_UNKNOWN')
    if values.size==0 or not np.isfinite(values).all():raise ValueError('MODEL_OUTPUT_NONFINITE')
    if np.any(values<0):raise ValueError('MODEL_OUTPUT_PHYSICALLY_IMPLAUSIBLE')
    result={'status':'OUTPUT_RANGE_UNVERIFIED','reason':'NO_REVIEWED_TARGET_SPECIFIC_RANGE_METADATA',
            'range_check':'NOT_PERFORMED','unit':'UNKNOWN','no_reference_labels_read':True}
    if require_verified:raise ValueError('OUTPUT_RANGE_UNVERIFIED')
    return result

def input_identity(dataset_id,meta):
    # Only a local reviewer can create the evidence; uploaded claims are not proof.
    p=ROOT/'nir_science/input_identity'/(key(dataset_id)+'.json')
    if not p.is_file():raise ValueError('INSTRUMENT_AND_REPRESENTATION_NOT_INDEPENDENTLY_VERIFIED')
    p=within(p,ROOT/'nir_science/input_identity');v=read(p)
    if v.get('status')!='VERIFIED' or v.get('dataset_id')!=dataset_id or v.get('packet_sha256')!=meta['packet_sha256'] or v.get('material')!='CORN' or v.get('axis_unit')!='nm' or v.get('axis_sha256')!=digest(np.arange(1100.,2500.,2.).tolist()) or v.get('instrument')!='M5' or meta.get('chat_upload',{}).get('instrument_declared')!='M5' or v.get('representation') not in ('ABSORBANCE','REFLECTANCE') or v.get('representation')!=meta.get('chat_upload',{}).get('representation') or not v.get('reviewer'):raise ValueError('INPUT_IDENTITY_EVIDENCE_INVALID')
    e=within(ROOT/v.get('evidence_path',''),ROOT/'nir_science')
    if not v.get('evidence_sha256') or sha(e)!=v['evidence_sha256']:raise ValueError('INPUT_IDENTITY_EVIDENCE_DRIFT')
    return v
