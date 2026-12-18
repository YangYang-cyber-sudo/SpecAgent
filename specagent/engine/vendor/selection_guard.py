"""The Agent candidate-selection guard (Round4B).

WHY THIS EXISTS
===============
In the Round4A development run the LLM-enabled SpecAgent selected the best-scoring program in
round 1 and then *switched away* from it in rounds 2 and 3, finishing materially worse than the
deterministic "best out-of-fold score first" rule. Nothing in the selection layer prevented
that, because the layer treated the model's latest proposal as the answer.

This module fixes the selection layer rather than the prompt. The invariant it enforces is
narrow and absolute:

    a proposal may IMPROVE the selected candidate, but it can never DISCARD or OVERRIDE the
    best candidate that the numerical backend has already VALIDATED.

Three further rules are structural, not conventional:

* **Evidence only.** The selected candidate is the argmin of the frozen primary metric over the
  ledger. The LLM's prose is recorded and has no path into the decision.
* **Immutable ledger.** Evaluations are appended; there is no API to remove, edit or reorder
  one. An attempted repeat append with different content raises.
* **Invalid cannot replace valid.** A candidate whose evaluation failed, was refused, or was
  never run is not eligible to be selected, and cannot displace a validated candidate.

The guard also refuses, by construction, any evaluation whose evidence came from a partition
outside the declared authorised scope, so evaluation or test labels cannot enter the decision.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------------- result states
VALID = "VALID"
INVALID_SCORE = "INVALID_SCORE"
EVALUATION_FAILED = "EVALUATION_FAILED"
REFUSED_OUT_OF_SCOPE = "REFUSED_OUT_OF_SCOPE"

#: States that may be selected. Deliberately a whitelist: a new state is not selectable until
#: someone adds it here on purpose.
SELECTABLE_STATES = frozenset({VALID})


class SelectionGuardError(RuntimeError):
    """A guard invariant would be violated. Raised rather than logged."""


class LedgerImmutabilityError(SelectionGuardError):
    """An attempt was made to alter an evaluation already recorded."""


class OutOfScopeEvidence(SelectionGuardError):
    """Evidence was offered from a partition the run was not authorised to use."""


@dataclass(frozen=True)
class EvaluationRecord:
    """One immutable ledger entry.

    ``score`` must already be computed by the numerical backend on authorised data. ``lower_is
    _better`` is carried on the guard, not here, so one run has one metric direction.
    """

    sequence: int
    candidate_id: str
    state: str
    score: float | None
    provenance: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        payload = json.dumps(
            {"sequence": self.sequence, "candidate_id": self.candidate_id, "state": self.state,
             "score": self.score, "provenance": self.provenance,
             "detail": dict(self.detail)},
            sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest().upper()

    def as_dict(self) -> dict[str, Any]:
        return {"sequence": self.sequence, "candidate_id": self.candidate_id,
                "state": self.state, "score": self.score, "provenance": self.provenance,
                "detail": dict(self.detail), "digest": self.digest()}


@dataclass(frozen=True)
class ProposalDecision:
    """What the guard decided about one proposal, with the reason recorded."""

    proposed_candidate_id: str
    decision: str                       # ACCEPTED_AS_SELECTED | ACCEPTED_AS_BEST | REJECTED
    selected_candidate_id: str
    reason: str
    llm_text_ignored: bool
    llm_text_excerpt: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"proposed_candidate_id": self.proposed_candidate_id, "decision": self.decision,
                "selected_candidate_id": self.selected_candidate_id, "reason": self.reason,
                "llm_text_ignored": self.llm_text_ignored,
                "llm_text_excerpt": self.llm_text_excerpt}


class BestSoFarGuard:
    """Deterministic best-so-far selection over an immutable ledger of backend evaluations.

    Parameters
    ----------
    lower_is_better:
        The direction of the frozen primary metric. Fixed at construction so it cannot be
        flipped mid-run.
    authorised_provenance:
        The set of provenance tags this run may consume evidence from. Anything else is refused
        at append time, which is how test-label evidence is kept out of the decision.
    """

    def __init__(self, *, lower_is_better: bool = True,
                 authorised_provenance: Iterable[str] = ()) -> None:
        self._lower_is_better = bool(lower_is_better)
        self._authorised = frozenset(authorised_provenance)
        self._ledger: list[EvaluationRecord] = []
        self._decisions: list[ProposalDecision] = []
        self._seen: dict[str, EvaluationRecord] = {}

    # ------------------------------------------------------------------ read side
    @property
    def lower_is_better(self) -> bool:
        return self._lower_is_better

    @property
    def authorised_provenance(self) -> frozenset[str]:
        return self._authorised

    def ledger(self) -> tuple[EvaluationRecord, ...]:
        """The immutable ledger. A tuple, so a caller cannot mutate it in place."""
        return tuple(self._ledger)

    def decisions(self) -> tuple[ProposalDecision, ...]:
        return tuple(self._decisions)

    def valid_records(self) -> tuple[EvaluationRecord, ...]:
        return tuple(r for r in self._ledger if r.state in SELECTABLE_STATES)

    def best_validated(self) -> EvaluationRecord | None:
        """The best VALIDATED candidate, or None when nothing valid has been evaluated."""
        valid = self.valid_records()
        if not valid:
            return None
        best = valid[0]
        for r in valid[1:]:
            if self._is_better(r.score, best.score):
                best = r
        return best

    def selected_candidate_id(self) -> str | None:
        best = self.best_validated()
        return None if best is None else best.candidate_id

    def _is_better(self, a: float | None, b: float | None) -> bool:
        if a is None:
            return False
        if b is None:
            return True
        return a < b if self._lower_is_better else a > b

    def best_so_far_score(self) -> float | None:
        best = self.best_validated()
        return None if best is None else best.score

    # ------------------------------------------------------------------ write side
    def record_evaluation(self, candidate_id: str, state: str, score: float | None, *,
                          provenance: str, detail: Mapping[str, Any] | None = None,
                          allow_duplicate: bool = False) -> EvaluationRecord:
        """Append one backend evaluation to the ledger.

        Refuses (rather than repairs) an out-of-scope provenance, an unusable state/score
        combination, and any attempt to re-record a candidate with different content.
        """
        if not candidate_id or not isinstance(candidate_id, str):
            raise SelectionGuardError("candidate_id must be a non-empty string")
        if state not in (VALID, INVALID_SCORE, EVALUATION_FAILED, REFUSED_OUT_OF_SCOPE):
            raise SelectionGuardError("unknown evaluation state %r" % state)
        if self._authorised and provenance not in self._authorised:
            raise OutOfScopeEvidence(
                "provenance %r is outside the authorised set %s; evidence from an "
                "unauthorised partition may not enter the selection ledger"
                % (provenance, sorted(self._authorised)))
        if state == VALID:
            if score is None or not isinstance(score, (int, float)):
                raise SelectionGuardError(
                    "state VALID requires a numeric score from the backend")
            score = float(score)
        else:
            # a non-valid state must not smuggle a usable score in
            if score is not None:
                raise SelectionGuardError(
                    "state %s must not carry a score; a failed or refused evaluation cannot be "
                    "made comparable to a valid one" % state)
            score = None

        prior = self._seen.get(candidate_id)
        if prior is not None and not allow_duplicate:
            if prior.state == state and prior.score == score and prior.provenance == provenance:
                # an identical re-record is a no-op, not an error: it keeps a retry idempotent
                return prior
            raise LedgerImmutabilityError(
                "candidate %r is already recorded as state=%s score=%r; the ledger is "
                "append-only and an existing evaluation may not be revised"
                % (candidate_id, prior.state, prior.score))

        rec = EvaluationRecord(sequence=len(self._ledger), candidate_id=candidate_id,
                               state=state, score=score, provenance=provenance,
                               detail=dict(detail or {}))
        self._ledger.append(rec)
        self._seen[candidate_id] = rec
        return rec

    def consider_proposal(self, proposed_candidate_id: str, *,
                          llm_text: str = "") -> ProposalDecision:
        """Apply the guard to a proposal, and record the decision with its reason.

        The proposal is only ever *considered*. Whether it becomes the answer depends solely on
        the ledger, so ``llm_text`` cannot influence the outcome; it is retained for audit and
        is explicitly marked as ignored in the decision.
        """
        if not proposed_candidate_id:
            d = ProposalDecision("", "REJECTED", self.selected_candidate_id() or "",
                                 "empty proposal", bool(llm_text), llm_text[:200])
            self._decisions.append(d)
            return d

        rec = self._seen.get(proposed_candidate_id)
        best = self.best_validated()
        best_id = None if best is None else best.candidate_id

        if rec is None:
            decision, reason = "REJECTED", ("candidate was never evaluated by the backend, so "
                                            "it has no valid score and cannot be selected")
        elif rec.state not in SELECTABLE_STATES:
            decision, reason = "REJECTED", ("candidate evaluation state is %s, which is not "
                                            "selectable; a failed or refused evaluation cannot "
                                            "displace a validated candidate" % rec.state)
        elif best is None:
            decision, reason = "ACCEPTED_AS_SELECTED", "first validated candidate in the ledger"
        elif rec.candidate_id == best_id:
            decision, reason = "ACCEPTED_AS_BEST", "proposal is already the best validated"
        elif self._is_better(rec.score, best.score):
            decision, reason = ("ACCEPTED_AS_SELECTED",
                                "proposal improves on the incumbent best validated score")
        else:
            decision, reason = ("REJECTED",
                                "proposal is worse than the incumbent best validated candidate "
                                "(%r vs %r); the incumbent is retained" % (rec.score, best.score))

        d = ProposalDecision(proposed_candidate_id, decision, self.selected_candidate_id() or "",
                             reason, bool(llm_text), llm_text[:200])
        self._decisions.append(d)
        return d

    # ------------------------------------------------------------------ export
    def state(self) -> dict[str, Any]:
        best = self.best_validated()
        return {
            "lower_is_better": self._lower_is_better,
            "authorised_provenance": sorted(self._authorised),
            "n_evaluations": len(self._ledger),
            "n_valid": len(self.valid_records()),
            "best_validated": None if best is None else best.as_dict(),
            "selected_candidate_id": self.selected_candidate_id(),
            "ledger": [r.as_dict() for r in self._ledger],
            "decisions": [d.as_dict() for d in self._decisions],
            "ledger_digest": self.ledger_digest(),
        }

    def ledger_digest(self) -> str:
        h = hashlib.sha256()
        for r in self._ledger:
            h.update(r.digest().encode())
        return h.hexdigest().upper()


__all__ = ["BestSoFarGuard", "EvaluationRecord", "LedgerImmutabilityError",
           "OutOfScopeEvidence", "ProposalDecision", "SELECTABLE_STATES", "SelectionGuardError",
           "EVALUATION_FAILED", "INVALID_SCORE", "REFUSED_OUT_OF_SCOPE", "VALID"]
