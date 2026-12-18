import argparse,json,sys
from .common import ROOT,verify_engine
from .native import app_config,install_loader,transport
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'WEB_CONFIG.json'));a=p.parse_args()
 cfg=app_config(a.config,require_live=False);count=verify_engine()
 import numpy,scipy,sklearn,joblib,threadpoolctl,matplotlib
 deps={x.__name__:x.__version__ for x in (numpy,scipy,sklearn,joblib,threadpoolctl,matplotlib)}
 result=dict(frozen_source_files=count,python=sys.version,dependencies=deps,mode='REPLAY_READY',new_fits=0,new_llm_calls=0,
  new_dependencies='NONE;stdlib API/UI plus existing numerical and matplotlib packages')
 if cfg['enable_live']:
  app_config(a.config);install_loader();transport(cfg);result['mode']='LIVE_INTERFACE_PREFLIGHT_PASS_NOT_REAL_ACCEPTANCE'
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
