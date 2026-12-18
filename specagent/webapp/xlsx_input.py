"""Read numeric .xlsx with stdlib only. Never evaluate formulas or follow external links."""
import csv,io,posixpath,re,zipfile
from xml.etree import ElementTree as ET
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
def to_csv(raw,sheet=None):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist();names={i.filename for i in infos}
        if len(names)!=len(infos) or len(infos)>3000 or sum(i.file_size for i in infos)>128*1024*1024:raise ValueError('XLSX_ARCHIVE_LIMIT')
        if any(i.flag_bits&1 or i.filename.startswith('/') or '..' in i.filename.replace('\\','/').split('/') for i in infos):raise ValueError('XLSX_UNSAFE_PATH_OR_ENCRYPTED')
        if any(n.endswith('.bin') or n.startswith('xl/externalLinks/') for n in names):raise ValueError('XLSX_MACROS_OR_EXTERNAL_LINKS_NOT_ALLOWED')
        def xml(name):
            b=z.read(name)
            if re.search(br'<!\s*(?:DOCTYPE|ENTITY)',b,re.I):raise ValueError('XLSX_XML_ENTITY_DENIED')
            return ET.fromstring(b)
        workbook=xml('xl/workbook.xml');rels=xml('xl/_rels/workbook.xml.rels');links={}
        for r in rels:
            if r.get('TargetMode')=='External':raise ValueError('XLSX_EXTERNAL_RELATIONSHIP_DENIED')
            target=r.get('Target','')
            target=posixpath.normpath(target.lstrip('/') if target.startswith('/') else 'xl/'+target)
            if not target.startswith('xl/') or '..' in target.split('/'):raise ValueError('XLSX_RELATIONSHIP_PATH')
            links[r.get('Id')]=target
        sheets=workbook.findall('s:sheets/s:sheet',NS)
        if sheet is None:
            if len(sheets)!=1:raise ValueError('XLSX_MULTIPLE_SHEETS_SPECIFY_SHEET_NAME')
            selected=sheets[0]
        else:
            found=[s for s in sheets if s.get('name')==sheet]
            if len(found)!=1:raise ValueError('XLSX_SHEET_NOT_FOUND')
            selected=found[0]
        path=links.get(selected.get('{'+REL+'}id'))
        if path not in names or not path.startswith('xl/worksheets/'):raise ValueError('XLSX_WORKSHEET_RELATIONSHIP')
        shared=[]
        if 'xl/sharedStrings.xml' in names:
            for s in xml('xl/sharedStrings.xml').findall('s:si',NS):shared.append(''.join(t.text or '' for t in s.iter('{'+NS['s']+'}t')))
        rows=[]
        for row in xml(path).findall('s:sheetData/s:row',NS):
            values={}
            for c in row.findall('s:c',NS):
                if c.find('s:f',NS) is not None:raise ValueError('XLSX_FORMULA_NOT_ACCEPTED_EXPORT_VALUES_ONLY')
                match=re.fullmatch(r'([A-Z]+)[1-9][0-9]*',c.get('r',''))
                if not match:raise ValueError('XLSX_CELL_COORDINATE')
                col=0
                for ch in match[1]:col=col*26+ord(ch)-64
                if col>4000 or col in values:raise ValueError('XLSX_COLUMN_LIMIT_OR_DUPLICATE')
                kind=c.get('t','n');v=c.find('s:v',NS);text=v.text if v is not None and v.text is not None else ''
                if kind=='s':
                    try:text=shared[int(text)]
                    except (ValueError,IndexError):raise ValueError('XLSX_SHARED_STRING')
                elif kind=='inlineStr':text=''.join(t.text or '' for t in c.iter('{'+NS['s']+'}t'))
                elif kind not in ('n','str'):raise ValueError('XLSX_BOOLEAN_DATE_OR_ERROR_NOT_NUMERIC')
                values[col]=text
            if not values:raise ValueError('XLSX_EMPTY_ROW_REVIEW_REQUIRED')
            rows.append(values)
            if len(rows)>10001:raise ValueError('XLSX_ROW_LIMIT')
        if not rows:raise ValueError('XLSX_EMPTY_SHEET')
        width=max(rows[0]);body=[]
        for r in rows:
            if max(r)>width:raise ValueError('XLSX_DATA_OUTSIDE_HEADER')
            body.append([r.get(i,'') for i in range(1,width+1)])
        out=io.StringIO();csv.writer(out).writerows(body)
        return out.getvalue().encode('utf-8'),dict(format='XLSX_VALUES_ONLY',sheet=selected.get('name'),rows=len(rows)-1,formula_evaluation=False,external_links=False)
