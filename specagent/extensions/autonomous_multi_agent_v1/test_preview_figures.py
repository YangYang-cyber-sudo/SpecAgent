import os
import tempfile,unittest
from pathlib import Path
from .preview_figures import create
from .shadow_models import MODELS

class PreviewFiguresTest(unittest.TestCase):
 def test_current_local_and_missing_global_archive(self):
  c={'status':'SUPPORTED','target':'oil','axis_nm':list(range(1100,2500,2)),'vip':[1.]*700,'coefficient_preprocessed_y_units':[0.]*700,'coefficient_standardized_x_and_y':[0.]*700,'local_contributions':[0.]*700,'baseline':1.,'intervals':[]}
  r={'target':'oil','status':'TRAINING_REPLAY_ONLY','model_sha256':MODELS['oil'],'critic_check':{'status':'CHECKED'},'raw_prediction':1.,'contribution':c}
  with tempfile.TemporaryDirectory() as d:
   v=create(d,{'targets':[r]},Path(d)/'missing.zip');self.assertEqual(len(v),1);self.assertEqual(v[0]['source'],'CURRENT_MODEL_CALCULATION');self.assertTrue((Path(d)/v[0]['path']).is_file())
 def test_pinned_global_figures_are_copied_not_redrawn(self):
  import zipfile,hashlib
  archive=Path(os.environ.get('SPECAGENT_PREVIEW_ARCHIVE','SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip'))
  if not archive.is_file():self.skipTest('Original P01 archive required')
  c={'status':'SUPPORTED','target':'oil','axis_nm':list(range(1100,2500,2)),'vip':[1.]*700,'coefficient_preprocessed_y_units':[0.]*700,'coefficient_standardized_x_and_y':[0.]*700,'local_contributions':[0.]*700,'baseline':1.,'intervals':[]}
  r={'target':'oil','status':'TRAINING_REPLAY_ONLY','model_sha256':MODELS['oil'],'critic_check':{'status':'CHECKED'},'raw_prediction':1.,'contribution':c}
  with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(archive) as z:
   v=create(d,{'targets':[r]},archive);self.assertEqual(len(v),3)
   for kind in ('vip','standardized_coefficient'):
    self.assertEqual((Path(d)/'preview_contribution_figures'/('oil_'+kind+'.png')).read_bytes(),z.read('figures_600dpi/oil_'+kind+'.png'))
 def test_denied_target_produces_no_figure(self):
  with tempfile.TemporaryDirectory() as d:
   v=create(d,{'targets':[{'target':'oil','status':'ABSTAIN'}]},Path(d)/'missing.zip');self.assertEqual(v,[])
if __name__=='__main__':unittest.main()
