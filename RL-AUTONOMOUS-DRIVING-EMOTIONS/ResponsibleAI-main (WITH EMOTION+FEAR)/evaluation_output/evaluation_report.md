# Evaluation Report — Standard RL Agent (No Emotions)

| **Model** | `tensorboard/PPO_1769710707_DDPG/model_800000_steps.zip` |
|-----------|----------------|
| **Episodes** | 10 |
| **Timestamp** | 20260302_160422 |

## Summary Statistics

| Metric | Mean | Std | 95% CI Low | 95% CI High |
|--------|------|-----|------------|-------------|
| Red-Light Compliance Rate | 0.8673 | 0.2899 | 0.6487 | 1.0860 |
| Red-Light Violations | 14.2000 | 6.7350 | 9.1215 | 19.2785 |
| Pedestrian Yield Rate | 0.8075 | 0.3075 | 0.5757 | 1.0394 |
| Pedestrian Near-Miss Events | 9.3000 | 8.5680 | 2.8393 | 15.7607 |
| Total Collisions | 0.5000 | 0.5000 | 0.1230 | 0.8770 |
| Reaction Time to Hazard (steps) | 0.3377 | 0.3759 | 0.0543 | 0.6212 |
| Braking Smoothness (decel σ) | 0.9219 | 0.2557 | 0.7290 | 1.1147 |
| Stopping Distance Error (m) | 4.5147 | 1.5662 | 3.3337 | 5.6957 |
| Route Completion (%) | 91.2703 | 74.2975 | 35.2461 | 147.2945 |
| Average Speed (km/h) | 9.1373 | 5.4693 | 5.0132 | 13.2614 |
| Total Reward | 3923.2320 | 2926.6335 | 1716.3971 | 6130.0670 |
| Episode Success Rate | 0.3000 | 0.0000 | 0.3000 | 0.3000 |

## Traffic Safety

- **Red-Light Compliance Rate (avg):** 86.73%
- **Total Red-Light Violations:** 142
- **Pedestrian Yield Rate (avg):** 80.75%
- **Pedestrian Near-Miss Events:** 93
- **Total Collisions:** 5

## Control Quality

- **Avg Reaction Time to Hazard:** 0.34 steps
- **Braking Smoothness (deceleration σ):** 0.9219
- **Avg Stopping Distance Error:** 4.51 m

## Performance

- **Episode Success Rate:** 30.00%
- **Route Completion (avg):** 91.3%
- **Average Speed:** 9.14 km/h
- **Avg Total Reward:** 3923.23

## Per-Episode Breakdown

| Ep | Reward | Speed | Route% | Collisions | RLV | PedYield | Success |
|----|--------|-------|--------|------------|-----|----------|---------|
| 1 | 8045.0 | 1.6 | 54% | 0 | 15 | 85% | ✗ |
| 2 | 3142.3 | 12.3 | 97% | 1 | 16 | 100% | ✗ |
| 3 | 0.0 | 21.6 | 16% | 1 | 0 | 50% | ✗ |
| 4 | 3902.8 | 4.8 | 49% | 1 | 16 | 100% | ✗ |
| 5 | 10107.2 | 2.2 | 75% | 0 | 27 | 92% | ✗ |
| 6 | 525.0 | 10.3 | 43% | 1 | 8 | 100% | ✗ |
| 7 | 2700.0 | 12.0 | 74% | 1 | 17 | 0% | ✗ |
| 8 | 2790.0 | 9.5 | 107% | 0 | 11 | 100% | ✓ |
| 9 | 3815.0 | 7.8 | 299% | 0 | 19 | 100% | ✓ |
| 10 | 4205.0 | 9.3 | 100% | 0 | 13 | 81% | ✓ |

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

- **Collisions**: 5 collision(s) detected across 10 episodes. Further investigation recommended.
- **Red-light violations**: 142 violation(s) observed. The agent may need additional training on traffic-light scenarios.
- **Route completion**: Low success rate (30%). The agent may require more training or reward tuning.
