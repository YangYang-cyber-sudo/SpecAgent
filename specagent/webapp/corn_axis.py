"""Binding of the specifically audited server Corn CSV to the published MAT axis.
Other inputs remain unverified, including arbitrary self-declared native axes.
"""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from .common import ROOT
ARCHIVE_SHA='6D35FEE5A112ECEDF7B24B9B675EC527852F9BD288DEFAEFE508EC195E0FAA41'
CSV_SHA='8BF934E80269A0A7576FDD96C69C44FBF4EBFC4D3F8638D2C9413B1FD8D42924'
EVIDENCE_SHA='15C77A821EF6D37E1B069A8576020CD3D6E866169092791D47B06398F7121105'
PUBLIC_ZIP_SHA='8A2D1A03648B6AD334CAAAFA5D8377BF945BA1477A5082C4963D705D07CCA795'
MAT_SHA='E28FD4BE274A54CA57B1F2C67EF5A8BF4981F8314BCC73E4C64836FE658C46B5'

def verified(raw,axis,channels,instruments,unit):
    archive=ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip'
    if hashlib.sha256(raw).hexdigest().upper()!=CSV_SHA:return None
    if hashlib.sha256(archive.read_bytes()).hexdigest().upper()!=ARCHIVE_SHA:raise ValueError('CORN_AXIS_ARCHIVE_DRIFT')
    with zipfile.ZipFile(archive) as z:
        evidence=z.read('axis/AXIS_PROVENANCE_CHECK.json')
        if hashlib.sha256(evidence).hexdigest().upper()!=EVIDENCE_SHA:raise ValueError('CORN_AXIS_EVIDENCE_DRIFT')
        proof=json.loads(evidence)
    if proof['zip_sha256']!=PUBLIC_ZIP_SHA or proof['mat_sha256']!=MAT_SHA or proof['csv']['axis_identical_to_native'] is not True:raise ValueError('CORN_NATIVE_AXIS_PROOF_INVALID')
    a=np.asarray(axis,float);expected=np.arange(1100.,2500.,2.)
    if not np.array_equal(a,expected) or str(unit).lower()!='nm' or set(instruments)!={'M5'}:return None
    try:coords=[float(c[3:] if c.startswith('nm_') else c) for c in channels]
    except (ValueError,TypeError):return None
    if not np.array_equal(coords,expected):return None
    return dict(schema='CORN_AXIS_VERIFIED_V1',scope='ONLY_EXACT_AUDITED_CSV_M5',csv_sha256=CSV_SHA,acceptance_zip_sha256=ARCHIVE_SHA,
        official_source_zip_sha256=PUBLIC_ZIP_SHA,official_mat_sha256=MAT_SHA,axis_evidence_sha256=EVIDENCE_SHA,
        axis_origin='MAT_NATIVE_AXISSCALE',axis_unit='nm',unit_evidence='OFFICIAL_DOCUMENTATION',channel_order='EXACT_CSV_AXIS_EQUALS_MAT_AXISSCALE',
        limitations='Documented nm units and source-verified mapping do not prove chemical specificity. New or transformed inputs require separate validation.')
