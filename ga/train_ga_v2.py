"""Evolve the hackathon network, version 2.

    python ga/train_ga_v2.py --generations 1000 --workers 2

Children are mutated copies of one parent. When progress stalls, the population is
restarted from changed copies of the best network instead of random ones. The facing
direction is four on/off inputs, so no two directions look closer than they are.
"""

import numpy as np

from training import Population, parser, run


class GeneticAlgorithmV2(Population):
    def __init__(self, *args, divergence=0.35, **kwargs):
        super().__init__(*args, **kwargs)
        self.divergence = divergence

    def child(self, fitnesses):
        theta = self.select_parent(fitnesses)
        if self.crossover_p > 0 and np.random.random() < self.crossover_p:
            theta = self.mix(theta, self.select_parent(fitnesses))
        return self.mutate(theta)

    def restart(self):
        """Keep the elite and refill with copies of the best, partly changed."""
        best, size = self.pop[0], self.mut_scale * 2
        for i in range(self.elite, self.pop_size):
            hit = np.random.random(len(best)) < self.divergence
            self.pop[i] = np.where(hit, best + size * np.random.randn(len(best)).astype(np.float32), best)
        self.mut_scale = min(0.15, size)


def main():
    ap = parser(__doc__.splitlines()[0], crossover=0.0, phase_threshold=500, mix_adv=0, bomb_penalty=1.0,
                explore_bonus=1.0, logdir="logs/ga_ae_v2", output="model_v2.pt")
    ap.add_argument("--chc-divergence", type=float, default=0.35, help="share of the weights changed in a restart")
    args = ap.parse_args()
    run(GeneticAlgorithmV2, args, one_hot=True, divergence=args.chc_divergence)


if __name__ == "__main__":
    main()
