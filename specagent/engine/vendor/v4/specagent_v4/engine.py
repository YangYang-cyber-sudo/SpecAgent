import time
from pathlib import Path
import numpy as np
import joblib
from .common import Blocked,digest,sha,write,event,metrics
from .data import verify_cell
from .numerical import SpectralRegressor,SVRNotConverged
from .space import Domain,FAMILIES,MODELS,controls


class Budget:
    def __init__(self,root,K,limits=None):
        self.root=Path(root); self.K=K; self.limits=controls() if limits is None else limits
        self.start=time.monotonic(); self.fits=[]; self.model_invocations=0; self.transform_counts={}; self.current=None

    def boundary(self):
        if time.monotonic()-self.start>=self.limits['max_cell_seconds']: raise Blocked('CELL_WALL_CAP')
        if sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())>self.limits['max_output_bytes']: raise Blocked('OUTPUT_CAP')

    def fit(self,candidate,training,train_ids,identity,*,phase='INNER',svr_max_iter=200000):
        self.boundary()
        if phase not in ('INNER','FINAL_REFIT'): raise Blocked('FIT_PHASE')
        if phase=='INNER' and svr_max_iter!=200000: raise Blocked('INNER_SOLVER_DRIFT')
        if phase=='FINAL_REFIT' and svr_max_iter not in (500000,1000000): raise Blocked('FINAL_SOLVER_DRIFT')
        cap=3*self.K+4
        if len(self.fits)>=cap or sum(r['phase']==phase for r in self.fits)>=(3*self.K if phase=='INNER' else 4): raise Blocked('FIT_CAP_NO_EXPANSION')
        if any(r['identity']==identity for r in self.fits): raise Blocked('DUPLICATE_FIT')
        self.current=dict(identity=identity,status='STARTED',candidate_id=candidate['candidate_id'],training_ids=list(train_ids),
            estimator_fit_invoked=False,transform_fits=[],phase=phase,
            svr_max_iter=svr_max_iter if candidate['model']=='SVR_RBF' else None)
        self.fits.append(self.current); event(self.root/'fit_ledger.jsonl','FIT',**self.current)
        pos={s:i for i,s in enumerate(training.ids)}; ix=[pos[s] for s in train_ids]
        model=SpectralRegressor(candidate,training.axis,training.channels,training.axis_segments); start=time.monotonic()
        try:
            model.fit(training.X[ix],training.y[ix],train_ids,budget=self,svr_max_iter=svr_max_iter)
            self.current.update(status='COMPLETED',wall_seconds=time.monotonic()-start,metadata=model.metadata())
            return model
        except Exception as exc:
            self.current.update(status='FAILED',wall_seconds=time.monotonic()-start,exception=type(exc).__name__,reason=str(exc))
            if isinstance(exc,SVRNotConverged): self.current['metadata']=model.metadata()
            raise
        finally:
            event(self.root/'fit_ledger.jsonl','FIT',**self.current); self.current=None

    def before_model(self,model):
        self.boundary()
        self.model_invocations+=1; self.current['estimator_fit_invoked']=True
        self.current['transform_fits']=list(model.transform_fits)
        # Persist invocation BEFORE calling sklearn.fit; a crash is not reported as zero.
        event(self.root/'fit_ledger.jsonl','ESTIMATOR_INVOKED',**self.current)

    def before_transform(self,name):
        self.boundary(); self.transform_counts[name]=self.transform_counts.get(name,0)+1
        event(self.root/'fit_ledger.jsonl','TRANSFORM_FIT_INVOKED',identity=self.current['identity'],transform=name,training_ids=self.current['training_ids'])


class Session:
    def __init__(self,training,cell,root,K,reused):
        self.training=training; self.inner=cell['inner']; self.identity={k:cell[k] for k in ('seed','fold')}; self.root=Path(root)
        self.K=K; self.records=[]; self.budget=Budget(root,K); self.guard=reused.Guard(authorised_provenance=('train_inner_cv',))
        self.domain=Domain(training.X.shape[1],min(len(f['train_ids']) for f in self.inner))
        self.context=digest(dict(ids=training.ids,groups=training.groups,axis=training.axis.tolist(),X=training.X.tolist(),y=training.y.tolist(),inner=self.inner))

    def emit(self,name,**kw): event(self.root/'search_events.jsonl',name,**kw)
    def has(self,cid): return any(r['candidate_id']==cid for r in self.records)
    def get(self,cid): return next((r for r in self.records if r['candidate_id']==cid),None)
    def coverage(self):
        return dict(family_attempts=[sum(r['candidate']['preprocessing']==f for r in self.records) for f in FAMILIES],
            model_attempts={m:sum(r['candidate']['model']==m for r in self.records) for m in MODELS},
            valid_candidates=sum(r['status']=='VALID' for r in self.records),attempted_candidates=len(self.records))

    def evaluate(self,c):
        self.domain.validate(c); self.budget.boundary()
        if len(self.records)>=self.K or self.has(c['candidate_id']): raise Blocked('CANDIDATE_CAP_OR_DUPLICATE')
        root=self.root/('candidate_%03d'%len(self.records)); root.mkdir(exist_ok=False)
        record=dict(candidate_id=c['candidate_id'],candidate=c,status='PENDING'); write(root/'candidate.json',c)
        rows=[]; folds=[]; pos={s:i for i,s in enumerate(self.training.ids)}; before=len(self.budget.fits); start=time.monotonic()
        try:
            for fi,f in enumerate(self.inner):
                model=self.budget.fit(c,self.training,f['train_ids'],'%s:inner%s'%(c['candidate_id'],fi))
                ix=[pos[s] for s in f['validation_ids']]; pred=model.predict(self.training.X[ix])
                part=[dict(sample_id=s,inner_fold=fi,y_true=float(self.training.y[pos[s]]),y_pred=float(p)) for s,p in zip(f['validation_ids'],pred)]
                rows+=part; folds.append(dict(inner_fold=fi,train_ids=f['train_ids'],validation_ids=f['validation_ids'],metrics=metrics([r['y_true'] for r in part],[r['y_pred'] for r in part]),fitted_state=model.metadata()))
            if len(rows)!=len(self.training.ids) or {r['sample_id'] for r in rows}!=set(self.training.ids): raise Blocked('INNER_OOF_NOT_EXACT')
            m=metrics([r['y_true'] for r in rows],[r['y_pred'] for r in rows]); record.update(status='VALID',inner_metrics=m)
            write(root/'inner_predictions.json',rows); write(root/'inner_fold_results.json',folds)
            record['evidence']=dict(inner_predictions_sha256=sha(root/'inner_predictions.json'),inner_fold_results_sha256=sha(root/'inner_fold_results.json'))
            self.guard.record_evaluation(c['candidate_id'],'VALID',m['RMSE'],provenance='train_inner_cv',detail=record['evidence']); self.guard.consider_proposal(c['candidate_id'])
        except Exception as exc:
            # Numeric candidate failure consumes the attempt and actual fit costs.
            record.update(status='FAILED',exception=type(exc).__name__,reason=str(exc))
            self.guard.record_evaluation(c['candidate_id'],'EVALUATION_FAILED',None,provenance='train_inner_cv',detail={'reason':str(exc)})
            write(root/'FAILED.json',dict(record,partial_predictions=rows,partial_folds=folds))
            if isinstance(exc,Blocked) and str(exc) in ('FIT_CAP_NO_EXPANSION','CELL_WALL_CAP','OUTPUT_CAP'): raise
        finally:
            record.update(fit_episodes=len(self.budget.fits)-before,wall_seconds=time.monotonic()-start)
            self.records.append(record); write(root/'receipt.json',record); self.emit('CANDIDATE_RESULT',**record)
        return record

    def seal(self,reason):
        cid=self.guard.selected_candidate_id()
        if cid is None: raise Blocked('NO_VALID_MODEL_NO_DEFAULT_FALLBACK')
        record=self.get(cid); best=min(r['inner_metrics']['RMSE'] for r in self.records if r['status']=='VALID')
        if record['inner_metrics']['RMSE']!=best: raise Blocked('GUARD_SELECTION_NOT_INNER_BEST')
        seal=dict(candidate=record['candidate'],inner_RMSE=best,training_ids=list(self.training.ids),inner_sha256=digest(self.inner),
            records_sha256=digest(self.records),guard_state=self.guard.state(),guard_ledger=[v.as_dict() for v in self.guard.ledger()],
            stop_reason=reason,coverage=self.coverage(),outer_feedback_used=False,automatic_promotion=False)
        seal['selection_sha256']=digest(seal); write(self.root/'candidate_ledger.json',self.records); write(self.root/'selection_seal.json',seal)
        return seal


def refit_order(records,champion_id):
    valid=[r for r in records if r['status']=='VALID']
    champions=[r for r in valid if r['candidate_id']==champion_id]
    if len(champions)!=1 or champions[0]['inner_metrics']['RMSE']!=min(r['inner_metrics']['RMSE'] for r in valid): raise Blocked('REFIT_CHAMPION_NOT_INNER_BEST')
    return champions+sorted([r for r in valid if r['candidate_id']!=champion_id],key=lambda r:r['inner_metrics']['RMSE'])


def final_refit(training,records,seal,budget,root):
    """No query, outer labels, controller or search object is available here."""
    ranked=refit_order(records,seal['candidate']['candidate_id']); attempts=[]
    for r in ranked:
        c=r['candidate']
        limits=(500000,1000000) if c['model']=='SVR_RBF' else (500000,)
        for limit in limits:
            if len(attempts)>=4: raise Blocked('FINAL_REFIT_ATTEMPT_CAP_EXHAUSTED')
            identity='FINAL_REFIT_%02d'%(len(attempts)+1)
            attempt=dict(identity=identity,candidate_id=c['candidate_id'],status='STARTED',
                svr_max_iter=limit if c['model']=='SVR_RBF' else None,inner_RMSE=r['inner_metrics']['RMSE'])
            attempts.append(attempt); event(Path(root)/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
            try:
                model=budget.fit(c,training,list(training.ids),identity,phase='FINAL_REFIT',svr_max_iter=limit)
            except Exception as exc:
                attempt.update(status='FAILED',exception=type(exc).__name__,reason=str(exc))
                event(Path(root)/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
                if not isinstance(exc,SVRNotConverged): raise
                continue
            attempt.update(status='COMPLETED'); event(Path(root)/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
            deployment=dict(policy=controls()['final_refit'],selection_sha256=seal['selection_sha256'],
                inner_champion=seal['candidate'],inner_champion_metrics=ranked[0]['inner_metrics'],
                ranked_valid_candidate_ids=[x['candidate_id'] for x in ranked],attempts=attempts,
                deployed_candidate=c,deployed_inner_metrics=r['inner_metrics'],training_ids=list(training.ids),
                fitted_state=model.metadata(),fallback_used=c['candidate_id']!=seal['candidate']['candidate_id'],
                outer_feedback_used=False,additional_search_candidates=0,additional_llm_calls=0)
            deployment['deployment_sha256']=digest(deployment); write(Path(root)/'deployment_seal.json',deployment)
            return model,deployment
    raise Blocked('NO_CONVERGED_FINAL_MODEL')


def run_cell(data,cell,query,root,K,reused,controller,binding):
    verify_cell(data,cell); root=Path(root); root.mkdir(parents=True,exist_ok=False)
    write(root/'run_binding.json',binding); write(root/'cell_identity.json',dict(seed=cell['seed'],fold=cell['fold'],split_sha256=digest(cell)))
    # Only the outer-training copy and its inner membership enter search.
    training=data.subset(cell['train_ids']); session=Session(training,cell,root,K,reused); start=time.monotonic()
    try:
        reason=controller.run(session)
        if len(session.records)!=K: raise Blocked('FIXED_Q_NOT_COMPLETED')
        seal=session.seal(reason)
        model,deployment=final_refit(training,session.records,seal,session.budget,root)
        if query is None:
            pos={s:i for i,s in enumerate(data.ids)}; ids=list(cell['validation_ids']); ix=[pos[s] for s in ids]
            X=data.X[ix]; groups=[data.groups[i] for i in ix]
        else: X=query['X']; ids=list(query['ids']); groups=list(query['groups'])
        pred=model.predict(X)
        if pred.shape!=(len(ids),): raise Blocked('QUERY_PREDICTION_SHAPE')
        rows=[dict(sample_id=s,group=g,y_pred=float(p)) for s,g,p in zip(ids,groups,pred)]
        write(root/'prediction_seal.json',dict(selection_sha256=seal['selection_sha256'],deployment_sha256=deployment['deployment_sha256'],predictions_sha256=digest(rows),outer_truth_accessed_for_scoring=False))
        with (root/'selected_model.joblib').open('xb') as f: joblib.dump(model,f)
        write(root/'predictions.json',rows)
        result=dict(status='COMPLETE',candidate_attempts=len(session.records),valid_candidates=session.coverage()['valid_candidates'],
            selected_candidate=deployment['deployed_candidate'],inner_champion=seal['candidate'],
            inner_champion_metrics=deployment['inner_champion_metrics'],final_refit_attempts=len(deployment['attempts']),
            extra_final_fit_attempts=len(deployment['attempts'])-1,
            final_refit_wall_seconds=sum(r['wall_seconds'] for r in session.budget.fits if r['phase']=='FINAL_REFIT'),
            fallback_used=deployment['fallback_used'],deployment_sha256=deployment['deployment_sha256'],
            selected_model_sha256=sha(root/'selected_model.joblib'),selection_sha256=seal['selection_sha256'],
            training_metrics=metrics(training.y,model.predict(training.X)),inner_metrics=deployment['deployed_inner_metrics'],
            model_fit_episodes=len(session.budget.fits),estimator_fit_invocations=session.budget.model_invocations,
            transform_fit_counts=session.budget.transform_counts,llm_cost=controller.cost(),wall_seconds=time.monotonic()-start,
            validation_metrics=None,scientific_scope='SYNTHETIC' if data.synthetic else binding['exposure'],automatic_promotion=False)
        write(root/'cell_result.json',result); session.budget.boundary(); return result
    except Exception as exc:
        write(root/'RUN_FAILED.json',dict(status='FAILED',reason=str(exc),exception=type(exc).__name__,candidate_attempts=len(session.records),
            model_fit_episodes=len(session.budget.fits),estimator_fit_invocations=session.budget.model_invocations,
            final_refit_attempts=sum(r['phase']=='FINAL_REFIT' for r in session.budget.fits),
            extra_final_fit_attempts=max(0,sum(r['phase']=='FINAL_REFIT' for r in session.budget.fits)-1),
            inner_champion_id=session.guard.selected_candidate_id(),
            llm_cost=controller.cost(),wall_seconds=time.monotonic()-start,scientific_success_claim=False)); raise
