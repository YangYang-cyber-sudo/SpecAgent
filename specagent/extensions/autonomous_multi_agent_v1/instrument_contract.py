"""Training-contract gate: caller assertions are not reviewer evidence."""
import hashlib,json
from pathlib import Path

REQUIRED=('acquisition_method','spectral_representation','signal_unit','reference_correction','export_convention','existing_preprocessing')
TRUSTED_TRAINING_PROFILE_SHA256=frozenset()
TRUSTED_REVIEW_SHA256=frozenset()
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
def object_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest().upper()
def compatibility(training_profile,input_profile,axis,*,trusted_review=None):
 issues=[]
 if len(axis)!=700 or list(axis)!=list(range(1100,2500,2)):issues.append('WAVELENGTH_AXIS_MISMATCH')
 if input_profile.get('instrument_model')!='M5':issues.append('INSTRUMENT_MISMATCH_CALIBRATION_TRANSFER_REQUIRED')
 if training_profile.get('instrument_model')!='M5':issues.append('MODEL_INSTRUMENT_UNVERIFIED')
 for field in REQUIRED:
  a=training_profile.get(field,'UNKNOWN');b=input_profile.get(field,'UNKNOWN')
  if a in (None,'','UNKNOWN'):issues.append('TRAINING_'+field.upper()+'_UNVERIFIED')
  elif b in (None,'','UNKNOWN'):issues.append('INPUT_'+field.upper()+'_UNVERIFIED')
  elif a!=b:issues.append(field.upper()+'_MISMATCH_CALIBRATION_TRANSFER_REQUIRED')
 stable_input={k:input_profile.get(k,'UNKNOWN') for k in ('instrument_model',)+REQUIRED}
 if not isinstance(trusted_review,dict) or object_sha(trusted_review) not in TRUSTED_REVIEW_SHA256 or trusted_review.get('verification_status')!='VERIFIED_BY_AUTHORIZED_REVIEWER' or not trusted_review.get('evidence_sha256') or not trusted_review.get('reviewer') or trusted_review.get('training_profile_sha256')!=object_sha(training_profile) or trusted_review.get('input_profile_sha256')!=object_sha(stable_input):
  issues.append('REVIEWED_INPUT_EVIDENCE_REQUIRED')
 if training_profile.get('verification_status')!='VERIFIED_BY_AUTHORIZED_REVIEWER' or object_sha(training_profile) not in TRUSTED_TRAINING_PROFILE_SHA256:issues.append('TRAINING_CONTRACT_NOT_VERIFIED')
 return {'schema':'MODEL_INPUT_COMPATIBILITY_V1','status':'ABSTAIN' if issues else 'RESEARCH_CANDIDATE_ELIGIBLE','issues':issues,'declaration_status':'USER_DECLARED','independent_validation':False,'deployment_approved':False,'limitation':'A profile match and OOD screening do not establish independent predictive validation.'}
