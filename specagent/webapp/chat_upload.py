"""Adapt explicit single-spectrum columns or standard wide tables without guessing units."""
import csv,io,math,re
from .common import STORE,blobsha,read,write
from .intake import save_upload,MAX_UPLOAD

SOURCES=('UNSPECIFIED','SIMULATED','PUBLIC','SELF','OTHER')

def upload(raw,filename,source,axis_unit='UNKNOWN',root=STORE,instrument='',representation_declared='UNKNOWN'):
    if not isinstance(instrument,str) or len(instrument)>80:raise ValueError('INSTRUMENT_DECLARATION_INVALID')
    if representation_declared not in ('UNKNOWN','ABSORBANCE','REFLECTANCE'):raise ValueError('SPECTRAL_REPRESENTATION_INVALID')
    if source not in SOURCES:raise ValueError('SOURCE_CATEGORY_INVALID')
    if axis_unit not in ('UNKNOWN','nm'):raise ValueError('AXIS_UNIT_INVALID')
    if len(raw)>MAX_UPLOAD:raise ValueError('UPLOAD_TOO_LARGE')
    if not isinstance(filename,str) or len(filename)>200:raise ValueError('UPLOAD_FILENAME_INVALID')
    suffix=filename.lower().rsplit('.',1)[-1]
    if suffix not in ('csv','tsv','xlsx'):raise ValueError('CSV_TSV_XLSX_REQUIRED')
    text=raw;conversion='NONE';representation='UNKNOWN';sheet_conversion=None
    if suffix=='xlsx':
        from .xlsx_input import to_csv
        text,sheet_conversion=to_csv(raw,None)
    delimiter='\t' if suffix=='tsv' else ','
    rows=list(csv.reader(io.StringIO(text.decode('utf-8-sig')),delimiter=delimiter))
    if len(rows)<2 or any(len(row)!=len(rows[0]) for row in rows):raise ValueError('RECTANGULAR_DATA_REQUIRED')
    names=[x.strip().casefold() for x in rows[0]]
    if len(names)==2 and names[0] in ('wavelength','wavelength_nm') and names[1] in ('absorbance','reflectance'):
        try:wave=[float(row[0]) for row in rows[1:]];values=[float(row[1]) for row in rows[1:]]
        except (ValueError,IndexError):raise ValueError('NUMERIC_VALUES_REQUIRED_NO_SILENT_IMPUTATION')
        if len(wave)<3 or not all(math.isfinite(x) for x in wave+values) or any(b<=a for a,b in zip(wave,wave[1:])):raise ValueError('AXIS_ORDER_OR_LENGTH')
        if representation_declared not in ('UNKNOWN',names[1].upper()):raise ValueError('SPECTRAL_REPRESENTATION_CONFLICT')
        if names[0]=='wavelength_nm' and axis_unit=='UNKNOWN':axis_unit='nm'
        out=io.StringIO(newline='');writer=csv.writer(out);writer.writerow([str(x) for x in wave]);writer.writerow(values)
        text=out.getvalue().encode('utf-8');delimiter=',';conversion='EXPLICIT_TWO_COLUMN_SINGLE_SPECTRUM';representation=names[1].upper()
        rows=list(csv.reader(io.StringIO(text.decode()),delimiter=','))
    if representation=='UNKNOWN':representation=representation_declared
    headers=rows[0];features=[]
    for h in headers:
        try:float(h[3:] if h.startswith('nm_') else h)
        except ValueError:continue
        features.append(h)
    if len(features)<3:raise ValueError('EXPLICIT_AXIS_REQUIRED')
    if axis_unit=='UNKNOWN' and all(h.startswith('nm_') for h in features):axis_unit='nm'
    lower={h.strip().casefold():h for h in headers}
    mapping=dict(owner='USER_DECLARED_SOURCE_'+source,id=lower.get('sample_id'),group=lower.get('physical_id'),target=None,
        target_unit='SOURCE_NATIVE_REFERENCE_VALUE',axis_unit=axis_unit,features=features,delimiter=delimiter)
    meta=save_upload(text,mapping,root)
    folder=root/'datasets'/meta['dataset_id'];(folder/'ORIGINAL_UPLOAD.bin').write_bytes(raw)
    meta['chat_upload']=dict(source_category=source,instrument_declared=instrument.strip() or 'UNKNOWN',source_status='USER_DECLARED_NOT_INDEPENDENTLY_VERIFIED',
        original_sha256=blobsha(raw),original_filename=filename,conversion=conversion,representation=representation,
        excluded_columns=[x for x in headers if x not in features and x not in (mapping['id'],mapping['group'])],
        training_authorized=False,spreadsheet_conversion=sheet_conversion)
    write(folder/'DATASET.json',meta)
    return meta
