# RLHF Canary Report ❌

## Summary

**Status:** FAIL
**Baseline Run:** `dpo_smoke_1797907566_878d26db`
**Current Run:** `dpo_smoke_1797908854_1cb3c22d`

## Regression Checks

| Check | Status | Baseline | Current | Change | Threshold |
|-------|--------|----------|---------|--------|-----------|
| nan_steps | ✅ | - | 0.0000 | - | 0.0000 |
| inf_steps | ✅ | - | 0.0000 | - | 0.0000 |
| step_time_mean | ✅ | 1.25 | 0.2958 | -76.4% | 15.00 |
| tokens_per_sec | ✅ | 3,266 | 13,845 | +323.9% | 12.00 |
| max_memory | ✅ | 0.0000 | 0.0000 | +0.0% | 1,000 |
| loss_divergence | ✅ | - | - | - | - |
| final_loss | ❌ | 0.6983 | 8.71 | +1147.0% | 200.00 |

## Failed Checks

### ❌ final_loss

**Final loss increased by 1147.0% (threshold: 200.0%)**

- Baseline: 0.6983
- Current: 8.71
- Change: +1147.0%

No clear root cause identified.


## Performance Summary

| Metric | Baseline | Current | Change |
|--------|----------|---------|--------|
| Step Time (mean) | 1.2541s | 0.2958s | -76.4% |
| Tokens/sec | 3266 | 13845 | +323.9% |
| Peak Memory | 0MB | 0MB | +0.0% |

## Configuration

- **Model:** EleutherAI/pythia-70m
- **Max Steps:** 100
- **Batch Size:** 2
- **Gradient Accumulation:** 4
- **Max Length:** 256
- **Beta (DPO):** 0.1
