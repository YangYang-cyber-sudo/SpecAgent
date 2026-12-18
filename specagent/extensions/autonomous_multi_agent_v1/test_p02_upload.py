"""P02 upload: real spectra and model hashes; no model loading, LLM or fitting."""
import base64,io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np
from webapp.server import Handler
from webapp.store import Store
from webapp import corn_data,native
from .prepare_p02 import prepare
from . import research_preview

class P02Upload(unittest.TestCase):
 def test_real_p02_upload_and_bound_model_routing(self):
  with tempfile.TemporaryDirectory() as d, mock.patch('webapp.corn_applicability.training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')), mock.patch('joblib.load',side_effect=AssertionError('NO_MODEL_LOAD')):
   root=Path(d);path=root/'p02.csv';proof=prepare(path);self.assertEqual(proof['sample_id'],'CORN_P02');self.assertTrue(all(x['sample_identity']=='TRAINING_SAMPLE_CONFIRMED' for x in proof['models'].values()))
   store=Store(root)
   class Fake:
    app=SimpleNamespace(store=store,config='synthetic')
    def __init__(self,path,v):
     b=json.dumps(v).encode();self.path=path;self.rfile=io.BytesIO(b);self.headers={'Content-Length':str(len(b))};self.response=None
    def checks(self,v):pass
    def send(self,value,status=200,**kwargs):self.response=(status,value)
   f=Fake('/api/corn/datasets',{'content_base64':base64.b64encode(path.read_bytes()).decode(),'mapping':{'owner':'TEST_ONLY','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'M5'},'development_only_confirmed':True})
   real_save=corn_data.save_corn
   with mock.patch.object(corn_data,'save_corn',side_effect=lambda raw,mapping,root_arg:real_save(raw,mapping,root_arg)):Handler.do_POST(f)
   self.assertEqual(f.response[0],200);uid=f.response[1]['dataset_id'];data,ys,meta=corn_data.load_corn(uid,root)
   self.assertFalse(ys);self.assertEqual(data['X'].shape,(1,700));self.assertEqual(data['sample_ids'].tolist(),['CORN_P02']);self.assertTrue(np.array_equal(data['axis'],np.arange(1100.,2500.,2.)))
   with mock.patch.object(native,'app_config',return_value={}):
    f=Fake('/api/corn/multi-agent/runs',{'dataset_id':uid,'goal':'TEST_ONLY','seed':42,'authorize_real_llm':True,'development_only_confirmed':True,'sealed_p01_replay':False,'research_preview':True});Handler.do_POST(f)
   self.assertEqual(f.response[0],200);self.assertEqual(f.response[1]['dataset_id'],uid);self.assertEqual(f.response[1]['budget_max_llm_requests'],2)
   with mock.patch.object(research_preview,'predict_shadow',return_value={'status':'TRAINING_REPLAY_ONLY','raw_prediction':1.0}) as call:
    for t in ('moisture','oil','protein','starch'):
     r=research_preview.predict(t,data['X'],data['axis'],'CORN_P02','A','B',instrument='M5',axis_unit='nm');self.assertEqual(r['status'],'TRAINING_REPLAY_ONLY')
    self.assertEqual(call.call_count,4)
 def test_refuses_existing_file(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'existing.csv';p.write_text('keep')
   with self.assertRaises(FileExistsError):prepare(p)
   self.assertEqual(p.read_text(),'keep')
if __name__=='__main__':unittest.main()
