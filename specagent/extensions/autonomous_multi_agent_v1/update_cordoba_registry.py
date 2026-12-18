"""Create a new research registry with source-backed training instrument metadata."""
import argparse, hashlib, json
from pathlib import Path

REF={'Moisture':'50FC09756A98C8E1DD8FA60F47C0D1D068C0297DD17AE7D4E6909BE80E7F6986','Protein_RAW':'ABB0C46C1088C492AB9C2F3EB0826D4D8597831AADD81B941B48EAC0220DE727'}
def derive(registry,evidence_sha):
 if evidence_sha.lower()!='c52c5d85e5130d48b38ee0be79a5adb40e229b68cdee6f0d87f3b31bf63a1533':raise ValueError('OFFICIAL_METADATA_HASH_MISMATCH')
 v=json.loads(json.dumps(registry));records=[r for r in v.get('records',[]) if r.get('source_dataset')=='CORDOBA_141']
 if len(records)!=2 or {r.get('target') for r in records}!=set(REF):raise ValueError('CORDOBA_RECORDS_MISSING_OR_DUPLICATE')
 for r in records:
  if str(r.get('training_spectra_sha256','')).upper()!=REF[r['target']]:raise ValueError('TRAINING_SPECTRA_BINDING_MISMATCH')
  r.update(instrument='FOSS_NIRSystem5000',input_representation_status='AS_STORED_EXPORT_UNVERIFIED',training_instrument_metadata={'scans':32,'geometry':'REFLECTANCE','reference_material':'SPECTRALON','metadata_sha256':evidence_sha.lower(),'doi':'10.5281/zenodo.16759587','numeric_export':'AS_STORED_UNVERIFIED','community_specification':'REFLECTANCE_ORIGINAL_DECLARED','physical_representation_verified':False})
 return v
def main():
 p=argparse.ArgumentParser();p.add_argument('--registry',required=True);p.add_argument('--metadata-xlsx',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
 if out.exists():raise ValueError('OUTPUT_ALREADY_EXISTS')
 v=derive(json.loads(Path(a.registry).read_text(encoding='utf8')),hashlib.sha256(Path(a.metadata_xlsx).read_bytes()).hexdigest());out.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
