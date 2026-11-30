# Wood: GOAP vs HTN+GOAP (2026-11-28)

Real Minecraft 1.21 (CraftGround), world seed 731, goal: 5 logs and alive, 300 s limit, no monster, no learning.
4 start spots (`sites.json`), 2 repeats, 8 runs per brain. Straight path walking.

| brain | passed | mean time, passed runs | mean failed actions |
|---|---|---|---|
| GOAP | 8/8 | 41.5 s | 1.9 |
| HTN+GOAP | 7/8 | 54.7 s | 3.9 |

| spot | repeat | GOAP time / failed | HTN time / failed |
|---|---|---|---|
| forest train | 0 | 26.9 / 1 | 36.7 / 3 |
| forest held-out | 0 | 42.4 / 2 | 53.6 / 4 |
| plains train | 0 | 32.0 / 1 | 28.7 / 0 |
| plains held-out | 0 | 34.4 / 1 | 49.3 / 3 |
| forest train | 1 | 28.9 / 1 | 84.8 / 8 |
| forest held-out | 1 | 41.0 / 2 | 62.2 / 6 |
| plains train | 1 | 83.2 / 5 | 67.8 / 5 |
| plains held-out | 1 | 43.1 / 2 | timeout at 300 (3 logs) / 2 |

The timeout was a bug in the shared walking code: "approach" reported success while the log was still out of reach
and repeated 2600 times. Fixed afterwards; that one case then passed in 50.2 s with 3 failed actions.
The table above is from before the fix and was not rerun.

Limits: small sample; run-to-run variation is large; HTN's pickup retry can add to its failed-action count.
HTN has no equip step (the bot never has an axe). Result: no sign HTN helps for this job.
