"""Metrics from raw paired records, no model-authored scores or zero-filled unknown costs."""
from .common import Blocked, read, sha, metrics, clone


def aggregate_usage(rows,requests_issued=False):
    measured = [r['total_tokens']['value'] for r in rows if r['total_tokens']['status']=='OBSERVED_PROVIDER']
    complete = bool(rows or not requests_issued) and all(r['total_tokens']['status']=='OBSERVED_PROVIDER' for r in rows)
    return dict(total_tokens=sum(measured) if complete else None,
                known_tokens_lower_bound=sum(measured), usage_complete=complete,
                estimated_cost=None if rows or requests_issued else 0, cost_status='UNKNOWN' if rows or requests_issued else 'NOT_APPLICABLE')


def collect(entries):
    output = []
    for entry in entries:
        if entry['status'] != 'COMPLETED':
            output.append(dict(entry, metrics=None))
            continue
        root = entry['score_root']
        receipt = read(root/'SCORE_RECEIPT.json')
        if sha(root/'paired_predictions.json') != receipt['paired_sha']:
            raise Blocked('PAIRED_PREDICTION_HASH')
        rows = read(root/'paired_predictions.json')
        result = metrics([r['y_true'] for r in rows],[r['y_pred'] for r in rows])
        if result != receipt['metrics']:
            raise Blocked('RECOMPUTED_METRIC_MISMATCH')
        output.append(dict(method=entry['method'], status=entry['status'], metrics=result,
                           unit=entry['unit'], scope=receipt['evidence_kind']))
    return output
