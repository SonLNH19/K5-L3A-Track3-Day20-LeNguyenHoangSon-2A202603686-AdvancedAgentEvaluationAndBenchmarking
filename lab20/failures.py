"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

import copy
from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    # TODO(Block 3.8 – failure rules: infra & simulator): rules 5a and 4
    if rec["status"] == "error" or rec.get("termination_reason") in ("infra_error", "max_turns"):
        return FAILURE_BUCKETS[4], (f"rule 5a: status={rec['status']}, "
                                    f"termination_reason={rec.get('termination_reason')}")
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift:
        return FAILURE_BUCKETS[3], f"rule 4: {drift}"
    if audit.has_uncertainty(rec, rules):
        return FAILURE_BUCKETS[3], "rule 4: user simulator could not resolve the request (uncertainty marker)"
    # TODO(Block 3.9 – failure rule: tool error): rule 2 (unrecovered tool error)
    for i, (tc, res) in enumerate(calls):
        if tc["name"] in WRITE_TOOLS and res.startswith("Error"):
            recovered = any(tc2["name"] == tc["name"] and not res2.startswith("Error") for tc2, res2 in calls[i + 1:])
            if not recovered:
                return FAILURE_BUCKETS[1], (f"rule 2: {tc['name']} ({tc['id']}) returned \"{res[:90]}\" and was "
                                            f"never retried successfully")
    # TODO(Block 3.10 – failure rule: policy): rule 1 (replay, check before applying each write)
    env = RetailEnv(db=copy.deepcopy(fresh_db))
    for tc in good_writes:
        violated = check_action(env.db, tc["name"], tc["arguments"])
        if violated:
            return FAILURE_BUCKETS[0], (f"rule 1: {tc['name']} {tc['arguments']} violates {', '.join(violated)}")
        env.call(tc["name"], tc["arguments"])
    # TODO(Block 3.11 – failure rules: truncation & state): rule 5b, rule 3, else Other
    if not good_writes and any(m["role"] == "tool" and TRUNC in m["content"] for m in rec["messages"]):
        return FAILURE_BUCKETS[4], "rule 5b: tool output truncated by harness and no successful write call"
    golden_writes = [a for a in task["golden_actions"] if a["name"] in WRITE_TOOLS]
    golden_orders = {a["arguments"].get("order_id") for a in golden_writes}
    stray = [tc["arguments"].get("order_id") for tc in good_writes if tc["arguments"].get("order_id") not in golden_orders]
    if len(good_writes) < len(golden_writes) or stray:
        return FAILURE_BUCKETS[2], (f"rule 3: {len(good_writes)} successful write(s) vs {len(golden_writes)} golden"
                                    + (f"; wrote to non-golden order(s) {stray}" if stray else ""))
    return OTHER_BUCKET, f"no rule fired (termination_reason={rec.get('termination_reason')})"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    # TODO(Block 3.12 – prioritisation): Frequency x Fix-Leverage ranking
    total = len(rows)
    counts = Counter(r["bucket"] for r in rows)
    out = []
    for b in FAILURE_BUCKETS + [OTHER_BUCKET]:
        share = counts[b] / total if total else 0.0
        lev = float(leverage.get(b, 0.0))
        out.append({"bucket": b, "count": counts[b], "share": round(share, 4), "leverage": lev,
                    "priority_score": round(share * lev, 4)})
    out.sort(key=lambda r: (-r["priority_score"], -r["count"], r["bucket"]))
    for i, r in enumerate(out, start=1):
        r["rank"] = i
    return out
