import unittest
from unittest import mock
import numpy as np
from . import research_preview

class PreviewTest(unittest.TestCase):
 def setUp(self):
  self.x=np.arange(700,dtype=float).reshape(1,700);self.axis=np.arange(1100.,2500.,2.)
 def test_all_targets_use_existing_gated_predictor_without_labels(self):
  with mock.patch("webapp.corn_applicability.training",side_effect=AssertionError("LABEL_READ")), mock.patch("webapp.corn_applicability.training_spectra",return_value=(self.x,["P01"])), mock.patch.object(research_preview,"predict_shadow",return_value={"status":"TRAINING_REPLAY_ONLY","raw_prediction":1.0}) as call:
   for target in ("moisture","oil","protein","starch"):
    r=research_preview.predict(target,self.x,self.axis,"P01","A","B",instrument="M5",axis_unit="nm");self.assertEqual(r["scope"],"RESEARCH_PREVIEW_UNVALIDATED");self.assertEqual(r["status"],"TRAINING_REPLAY_ONLY")
   self.assertEqual(call.call_count,4)
 def test_unknown_or_mismatched_spectrum_abstains_before_model(self):
  with mock.patch("webapp.corn_applicability.training_spectra",return_value=(self.x,["P01"])), mock.patch.object(research_preview,"predict_shadow") as call:
   for X,axis,sid in ((self.x+1,self.axis,"P01"),(self.x,self.axis+1,"P01"),(self.x,self.axis,"UNKNOWN")):
    r=research_preview.predict("oil",X,axis,sid,"A","B",instrument="M5",axis_unit="nm");self.assertEqual(r["status"],"ABSTAIN");self.assertNotIn("raw_prediction",r)
   call.assert_not_called()
 def test_instrument_mismatch_refuses(self):
  with mock.patch.object(research_preview,"predict_shadow") as call:
   r=research_preview.predict("oil",self.x,self.axis,"P01","A","B",instrument="MP5",axis_unit="nm");self.assertEqual(r["status"],"ABSTAIN");call.assert_not_called()
 def test_existing_ood_rejection_not_promoted(self):
  with mock.patch("webapp.corn_applicability.training_spectra",return_value=(self.x,["P01"])), mock.patch.object(research_preview,"predict_shadow",return_value={"status":"ABSTAIN","reason":"STATISTICAL_OUT_OF_DOMAIN","model_predict_called":False}):
   r=research_preview.predict("oil",self.x,self.axis,"P01","A","B",instrument="M5",axis_unit="nm");self.assertEqual(r["reason"],"STATISTICAL_OUT_OF_DOMAIN");self.assertNotIn("raw_prediction",r)
 def test_errors_fail_closed(self):
  with mock.patch("webapp.corn_applicability.training_spectra",side_effect=OSError("test")):
   r=research_preview.predict("oil",self.x,self.axis,"P01","A","B",instrument="M5",axis_unit="nm");self.assertEqual(r["status"],"ABSTAIN");self.assertFalse(r["model_predict_called"])
if __name__=="__main__": unittest.main()
