# JARVIS Live Supervisor Evaluation — 2026-12-14

## Method

50 representative synthetic requests were sent individually through `DecisionRouter` with the configured `qwen2.5:3b` semantic classifier and configured JEV settings. No Brain conversation/session persistence or real user data was used. Per-case labels were declared before execution. A pass requires exact intent, route, and agent agreement. This measures routing, not answer factuality or full task completion.

## Results

- Exact route match: 38/50 (76.0%)
- False research delegations: 5
- Missed research requests: 0
- Malformed/failed routes: 0 (exceptions: 0)
- Latency: mean 0.41s; median 0.37s; p95 0.40s
- Decision source counts: {'qwen': 50}
- Model endpoint: `http://localhost:11434`; Brain model: `qwen2.5:3b`; JEV key configured: `False`

## Limitations

The expected labels are a compact hand-authored routing benchmark, not a statistically representative production distribution. Context examples are synthetic. Exact-match scoring treats sensible alternate classifications as failures and should be reviewed alongside the code's per-case output. Answer quality, citations, source support, and memory recall are not measured by this report.
