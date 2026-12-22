# Town02 PPO+BC+Vigilance evaluation

The frozen model ran 121 simulation episodes in 5.3 minutes. 120 passed, with 0 collisions and 0 red-light violations.

The post-crossing speed cap applied in 50 episodes and continued after policy vigilance reached zero in 50 episodes.

The persistent blackout is scored by the standard evaluator as an incomplete route. The car held position with clearance unconfirmed throughout the remainder of the episode.

- [Episode metrics](episodes.csv)
- [Scenario summaries](by_scenario.csv)
- [Evaluation summary](summary.json)
- [Run plan and checkpoint hashes](plan.json)
- [Per-tick CSV telemetry](dynamic/)
