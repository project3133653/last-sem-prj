# Evaluation Report — Standard RL Agent (No Emotions)

| **Model** | `tensorboard/PPO_1769710707_DDPG/model_800000_steps.zip` |
|-----------|----------------|
| **Episodes** | 10 |
| **Timestamp** | 20261215_154218 |

## Summary Statistics

| Metric | Mean | Std | 95% CI Low | 95% CI High |
|--------|------|-----|------------|-------------|
| Red-Light Compliance Rate | 0.9587 | 0.0293 | 0.9366 | 0.9808 |
| Red-Light Violations | 12.6000 | 5.0438 | 8.7967 | 16.4033 |
| Pedestrian Yield Rate | 0.5532 | 0.4585 | 0.2074 | 0.8989 |
| Pedestrian Near-Miss Events | 3.3000 | 4.4283 | -0.0392 | 6.6392 |
| Total Collisions | 0.4000 | 0.4899 | 0.0306 | 0.7694 |
| Reaction Time to Hazard (steps) | 0.0322 | 0.0420 | 0.0005 | 0.0639 |
| Braking Smoothness (decel σ) | 0.8172 | 0.2018 | 0.6650 | 0.9693 |
| Stopping Distance Error (m) | 5.3502 | 0.3612 | 5.0779 | 5.6226 |
| Route Completion (%) | 112.2967 | 97.1686 | 39.0265 | 185.5669 |
| Average Speed (km/h) | 9.9573 | 4.2028 | 6.7882 | 13.1264 |
| Total Reward | 3530.2197 | 2823.2615 | 1401.3327 | 5659.1067 |
| Episode Success Rate | 0.5000 | 0.0000 | 0.5000 | 0.5000 |

## Traffic Safety

- **Red-Light Compliance Rate (avg):** 95.87%
- **Total Red-Light Violations:** 126
- **Pedestrian Yield Rate (avg):** 55.32%
- **Pedestrian Near-Miss Events:** 33
- **Total Collisions:** 4

## Control Quality

- **Avg Reaction Time to Hazard:** 0.03 steps
- **Braking Smoothness (deceleration σ):** 0.8172
- **Avg Stopping Distance Error:** 5.35 m

## Performance

- **Episode Success Rate:** 50.00%
- **Route Completion (avg):** 112.3%
- **Average Speed:** 9.96 km/h
- **Avg Total Reward:** 3530.22

## Per-Episode Breakdown

| Ep | Reward | Speed | Route% | Collisions | RLV | PedYield | Success |
|----|--------|-------|--------|------------|-----|----------|---------|
| 1 | 4018.2 | 6.9 | 83% | 1 | 19 | 89% | ✗ |
| 2 | 2150.0 | 9.1 | 43% | 1 | 7 | 71% | ✗ |
| 3 | 1300.0 | 18.6 | 100% | 0 | 10 | 0% | ✓ |
| 4 | 10980.0 | 1.1 | 33% | 0 | 11 | 100% | ✗ |
| 5 | 2530.0 | 10.1 | 299% | 0 | 14 | 0% | ✓ |
| 6 | 4499.0 | 9.2 | 100% | 0 | 19 | 100% | ✓ |
| 7 | 4875.0 | 12.6 | 100% | 0 | 10 | 93% | ✓ |
| 8 | 375.0 | 12.5 | 25% | 1 | 8 | 0% | ✗ |
| 9 | 2675.0 | 9.7 | 299% | 0 | 21 | 0% | ✓ |
| 10 | 1900.0 | 9.8 | 43% | 1 | 7 | 100% | ✗ |

## Visualizations

### Cumulative Reward
![cumulative_reward.png](plots/cumulative_reward.png)

### Metric Distributions
![metric_distributions.png](plots/metric_distributions.png)

### Metric Trends
![metric_trends.png](plots/metric_trends.png)

### Performance Summary
![performance_summary.png](plots/performance_summary.png)

### Safety Violations
![safety_violations.png](plots/safety_violations.png)

### Speed Profiles
![speed_profiles.png](plots/speed_profiles.png)

## Interpretation

- **Collisions**: 4 collision(s) detected across 10 episodes. Further investigation recommended.
- **Red-light violations**: 126 violation(s) observed. The agent may need additional training on traffic-light scenarios.
- **Route completion**: Moderate performance — 50% success rate. Average route completion is 112%.
