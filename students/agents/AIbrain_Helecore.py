"""Helecore – symetrická síť 10 → 8 → 2 doplňuje řízení podle senzorů."""
import numpy as np


class AIbrain_Helecore:
    NAME = "Helecore"
    shapes = {"W1": (8, 10), "b1": (8,), "W2": (2, 8), "b2": (2,)}

    def __init__(self):
        self.score = self.speed = 0.0
        self.sigma = 0.12
        self.weights = {k: np.random.normal(0, 0.22, shape)
                        for k, shape in self.shapes.items()}

    def passcardata(self, x, y, speed):
        self.speed = speed

    def decide(self, data):
        if not any(data):
            return [1, 0, 0, 0]
        # Síť se podívá na trať i zrcadlově. Plyn je stejný, směr opačný.
        x = np.empty((10, 2))
        x[:9, 0] = data
        x[:9, 0] /= 1 + x[:9, 0]
        x[:9, 1] = x[8::-1, 0]
        x[9] = self.speed / 150
        w = self.weights
        hidden = np.tanh(w["W1"] @ x + w["b1"][:, None])
        steer, gas = np.tanh(w["W2"] @ hidden + w["b2"][:, None])

        # Kladný rozdíl znamená více místa vlevo.
        side, diag, ahead, fine = x[:4, 1] - x[:4, 0]
        turn = 0.6*side + diag + 0.7*ahead + 0.1*fine + 0.35*(steer[0]-steer[1])
        # Před zatáčkou snížíme cílovou rychlost podle volného prostoru.
        clear = max(0, min(data[4], data[3]+0.25, data[5]+0.25) - 0.85)
        target = 42 + min(85, 40*clear) + 18*(gas[0]+gas[1])
        return [int(self.speed < target), int(self.speed >= target),
                int(turn > 0.025), int(turn < -0.025)]

    def calculate_score(self, distance, time, no):
        # Při podobné vzdálenosti zvýhodníme delší jízdu bez nárazu.
        self.score = distance + 0.05*time

    def getscore(self):
        return self.score

    def mutate(self):
        # Velikost mutace se dědí a vyvíjí společně s vahami.
        self.sigma = float(np.clip(self.sigma*np.exp(np.random.normal(-0.04, 0.2)), 0.015, 0.3))
        for a in self.weights.values():
            a += np.random.normal(0, self.sigma, a.shape)*(np.random.random(a.shape) < 0.15)

    def store(self):
        self.parameters = self.get_parameters()

    def get_parameters(self):
        return {**{k: v.copy() for k, v in self.weights.items()}, "sigma": self.sigma}

    def set_parameters(self, parameters):
        weights = {}
        for k, shape in self.shapes.items():
            a = np.array(parameters[k], dtype=float, copy=True)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Neplatné váhy {k}")
            weights[k] = a
        sigma = float(np.asarray(parameters["sigma"]).item())
        if not 0.015 <= sigma <= 0.3:
            raise ValueError("Neplatná velikost mutace")
        self.weights, self.sigma = weights, sigma


