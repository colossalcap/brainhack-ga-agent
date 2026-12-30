"""Evolve the hackathon network, version 1.

    python ga/train_ga.py --generations 1000 --workers 2

Children mix the weights of two parents and are then mutated. When progress stalls,
most of the population is replaced with new random networks.
"""

import numpy as np

from training import Population, parser, run


class GeneticAlgorithm(Population):
    def __init__(self, *args, restart_fraction=0.7, diversity=0.95, **kwargs):
        super().__init__(*args, **kwargs)
        self.restart_fraction, self.diversity, self.refused = restart_fraction, diversity, 0

    def child(self, fitnesses):
        a, b = self.select_parent(fitnesses), self.select_parent(fitnesses)
        return self.mutate(self.mix(a, b) if np.random.random() <= self.crossover_p else a)

    def restart(self):
        """Replace the weakest with random networks and turn mutation up."""
        keep = max(self.elite, int(self.pop_size * (1 - self.restart_fraction)))
        self.pop = self.pop[:keep] + [self.newcomer() for _ in range(self.pop_size - keep)]
        self.mut_rate, self.mut_scale = min(0.15, self.mut_rate * 2), min(0.3, self.mut_scale * 2)
        self.refused = 0

    def admit(self, league):
        """Only if its weights point another way than those of the other champions.

        The bar drops a little every time one is turned away."""
        limit = max(0.70, self.diversity - 0.05 * self.refused)
        size, theta = np.linalg.norm, self.best_theta
        admitted = all(theta @ other / (size(theta) * size(other)) < limit for other in league)
        self.refused = 0 if admitted else self.refused + 1
        return admitted


def main():
    ap = parser(__doc__.splitlines()[0], crossover=0.9, phase_threshold=700, mix_adv=3, bomb_penalty=2.0,
                explore_bonus=0.1, logdir="logs/ga_ae", output="model.pt")
    ap.add_argument("--restart-fraction", type=float, default=0.7, help="share replaced when progress stalls")
    ap.add_argument("--league-diversity", type=float, default=0.95, help="highest cosine similarity in the league")
    args = ap.parse_args()
    run(GeneticAlgorithm, args, one_hot=False,
        restart_fraction=args.restart_fraction, diversity=args.league_diversity)


if __name__ == "__main__":
    main()
