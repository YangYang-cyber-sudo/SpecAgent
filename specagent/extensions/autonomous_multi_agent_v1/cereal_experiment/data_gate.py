"""Read-only Córdoba data loading and conservative duplicate audit."""
import io, json, hashlib, zipfile
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

AXIS = [str(x) for x in range(1100, 2500, 2)]
FILES = {'maize':'Maize', 'barley':'Barely', 'wheat':'Wheat'}

def load_data(path):
    frames=[]; hashes={}
    with zipfile.ZipFile(path) as archive:
        original=archive.read('raw/sensAIfood_UnivCordoba_v2.zip')
        if hashlib.sha256(original).hexdigest()!='c8a09b704a8903af0f73822310d153ea8138e0ac70cdf5eef538bc930bd570fd':raise ValueError('OFFICIAL_ARCHIVE_MISMATCH')
        official=zipfile.ZipFile(io.BytesIO(original))
        for label, prefix in FILES.items():
            name='raw/extracted/'+prefix+'_sensAIfood_UnivCordoba_v2.csv'
            raw=archive.read(name); hashes[name]=hashlib.sha256(raw).hexdigest()
            if raw!=official.read(name.rsplit('/',1)[-1]):raise ValueError('EXTRACTED_CSV_DOES_NOT_MATCH_OFFICIAL_ARCHIVE')
            df=pd.read_csv(io.BytesIO(raw), dtype={'ID':str})
            if list(df.columns[8:]) != AXIS or len(df.columns)!=708: raise ValueError('INVALID_SPECTRAL_AXIS')
            if not df['Cereal'].astype(str).str.lower().eq(label).all(): raise ValueError('CEREAL_BINDING_MISMATCH')
            if not df['Spectrometer'].eq('FOSS_NIRSystem5000').all(): raise ValueError('INSTRUMENT_MISMATCH')
            df['source_dataset']='sensAIfood_UnivCordoba_v2'
            df['source_file_class']=label
            frames.append(df)
    data=pd.concat(frames,ignore_index=True)
    if [len(x) for x in frames] != [141,178,149]: raise ValueError('UNEXPECTED_SAMPLE_COUNT')
    return data, hashes

def audit(df, near_rms=0.001, near_corr=0.99999, near_derivative_rms=0.00003):
    """Near thresholds are fixed conservative flags, not evidence of identity."""
    if list(df.columns[8:708]) != AXIS: raise ValueError('FEATURE_SCHEMA_MISMATCH')
    X=df.loc[:,AXIS].to_numpy(dtype=float)
    if not np.isfinite(X).all(): raise ValueError('NONFINITE_SPECTRUM')
    if df.ID.isna().any(): raise ValueError('MISSING_ID')
    within=df.duplicated(['source_file_class','ID'],keep=False)
    across=df.duplicated(['ID'],keep=False)
    duplicate_spectrum=pd.DataFrame(X).duplicated(keep=False)
    duplicate_row=df.duplicated(keep=False)
    derivative=savgol_filter(X,11,3,deriv=1,delta=2,axis=1)
    pairs=[]
    for i in range(len(X)):
        for j in range(i+1,len(X)):
            rms=float(np.sqrt(np.mean((X[i]-X[j])**2)))
            drms=float(np.sqrt(np.mean((derivative[i]-derivative[j])**2)))
            corr=float(np.corrcoef(X[i],X[j])[0,1]) if X[i].std()>0 and X[j].std()>0 else None
            if rms == 0 or (rms <= near_rms and drms <= near_derivative_rms and corr is not None and corr >= near_corr):
                pairs.append({'id_a':str(df.ID.iloc[i]),'id_b':str(df.ID.iloc[j]),'dataset_a':df.source_dataset.iloc[i], 'dataset_b':df.source_dataset.iloc[j], 'file_class_a':df.source_file_class.iloc[i], 'file_class_b':df.source_file_class.iloc[j], 'label_a':str(df.Cereal.iloc[i]),'label_b':str(df.Cereal.iloc[j]),'moisture_a':str(df.Moisture.iloc[i]),'moisture_b':str(df.Moisture.iloc[j]),'protein_a':str(df.Protein.iloc[i]),'protein_b':str(df.Protein.iloc[j]),'rms':rms,'derivative_rms':drms,'correlation':corr,'exact':bool(rms==0)})
    return {'samples':len(df),'within_dataset_duplicate_id_rows':int(within.sum()),'cross_dataset_duplicate_id_rows':int(across.sum()),'duplicate_spectrum_rows':int(duplicate_spectrum.sum()),'duplicate_rows':int(duplicate_row.sum()),'near_duplicate_pairs':pairs,'near_thresholds':{'rms':near_rms,'correlation':near_corr,'derivative_rms':near_derivative_rms},'limitations':['ID namespaces may overlap across datasets','Physical batch and repeat measurements not verified','Similarity does not prove duplication'], 'feature_columns':AXIS}

def assert_clean(a):
    if a['within_dataset_duplicate_id_rows']:
        raise ValueError('AMBIGUOUS_DUPLICATE_ID')


def groups_from_pairs(df, pairs):
    """Conservative connected components; preserve every row and its identity."""
    lookup={(str(row.source_file_class),str(row.ID)):i for i,row in enumerate(df.itertuples())}
    if len(lookup)!=len(df): raise ValueError('AMBIGUOUS_DUPLICATE_ID')
    parent=list(range(len(df)))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    for pair in pairs:
        a=lookup[(str(pair['file_class_a']),str(pair['id_a']))]; b=lookup[(str(pair['file_class_b']),str(pair['id_b']))]
        parent[find(a)]=find(b)
    return np.array([find(i) for i in range(len(df))],dtype=int)
