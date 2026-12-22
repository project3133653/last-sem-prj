"""Train a fresh baseline A policy. No implicit checkpoint loading."""
from stable_baselines3.common.callbacks import BaseCallback

from ppo_baseline import fresh_policy
from run_common import Trace, environment, parser


class TrainingTrace(BaseCallback):
    def __init__(self, file):
        super().__init__()
        self.trace = Trace(file)

    def _on_step(self):
        info = self.locals["infos"][0]
        self.trace.write({k: v for k, v in info.items()
                          if k not in ("episode", "terminal_observation", "TimeLimit.truncated")})
        return True


def main():
    p = parser(training=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--rollout", type=int, default=2048)
    args = p.parse_args()
    if args.rollout < 2 or args.steps < args.rollout or args.steps % args.rollout:
        p.error("Use a multiple of --rollout for --steps, with --rollout at least 2")
    batch = min(args.rollout, 64)
    if args.rollout % batch:
        p.error("Use a multiple of 64 for rollouts larger than 64")
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as file:
        policy = fresh_policy(env, args.seed, args.rollout)
        policy.learn(total_timesteps=args.steps, callback=TrainingTrace(file))
        policy.save(args.output_dir / "model.zip")


if __name__ == "__main__":
    main()
