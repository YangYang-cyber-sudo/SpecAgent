"""One owned, read-only QA job. Unknown interrupted jobs are not retried."""
import argparse
from .conversation import run_llm,chat_path
from .common import key
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--qa-id',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    try:run_llm(a.run_id,a.qa_id,a.config)
    finally:(chat_path(a.run_id)/key(a.qa_id)/'QA_PROCESS.lock').unlink(missing_ok=True)
