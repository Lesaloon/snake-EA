import numpy as np
import random
import math


class Layer:
    # Constructeur : produit une couche aléatoire
    def __init__(self, size, previousSize):
        # Section 2 : valeurs calculés par les neurones, on stocke l'aggregation pour éviter de la recalculer lors de la retropropagation
        self.aggregations = np.zeros(size, dtype="float64")
        self.outputs = np.zeros(size, dtype="float64")
        self.size = size

        # paramètres de la couche
        self.bias = np.array(
            [random.uniform(-0.3, 0.3) for _ in range(size)], dtype="float64"
        )  # un biais par neurone
        self.weights = np.array(
            [
                np.array(
                    [
                        random.uniform(
                            -1.0 / np.sqrt(previousSize), 1.0 / np.sqrt(previousSize)
                        )
                        for _ in range(previousSize)
                    ],
                    dtype="float64",
                )
                for _ in range(size)
            ]
        )  # pour chaque neurone, la liste des poids des arcs entrants (provenant de la couche précédente)

    # Prend en compte les valeurs de la couche précédente, y applique les poids et les biais pour calculer l'aggrégation, puis procède à l'application de la sigmoide.
    def compute(self, previousValues):
        self.aggregations = (previousValues * self.weights).sum(axis=1) + self.bias
        self.outputs = np.exp(-1 * self.aggregations)
        self.outputs = 1.0 / (1.0 + self.outputs)


class NeuralNet:
    # Constructeur, créer chaque couche du réseau en fonction des tailles passées en paramètres, les poids et les biais seront aléatoires
    def __init__(self, layerSizes, middle_passes=1, residual=False, encoder="raw",
                 normalized_distance=False):
        self.normalized_distance = normalized_distance
        self.encoder = encoder
        if encoder not in ("raw", "attention", "directions"):
            raise ValueError(f"Unknown input encoder: {encoder}")
        if encoder != "raw" and layerSizes[0] != {"attention": 12, "directions": 20}[encoder]:
            raise ValueError(f"Wrong input width for {encoder}")
        self.scorer = (np.array([random.uniform(-0.5, 0.5) for _ in range(3)])
                       if encoder == "attention" else None)
        self.residual = residual
        if residual and (len(layerSizes) < 4 or len(set(layerSizes[1:-1])) != 1):
            raise ValueError("Skip connections require square middle layers")
        self.middle_passes = middle_passes
        if middle_passes < 1 or (middle_passes > 1 and
                (len(layerSizes) != 4 or layerSizes[1] != layerSizes[2])):
            raise ValueError("Repeated passes require one square middle layer")
        self.layers = [
            Layer(layerSizes[i], layerSizes[i - 1] if i >= 1 else 0)
            for i in range(len(layerSizes))
        ]

    def getVector(self):
        res = np.array([])
        for layer in self.layers[1:]:
            res = np.concatenate((res, layer.bias))
            res = np.concatenate((res, layer.weights.flatten()))
        return np.concatenate((res, self.scorer)) if self.scorer is not None else res

    def gene_rows(self):
        """Writable parameter views in the genetic operators' original order."""
        for layer in self.layers[1:]:
            for i, weights in enumerate(layer.weights):
                yield layer.bias[i:i + 1]
                yield weights
        if self.scorer is not None:
            yield self.scorer

    def encode(self, features):
        if self.encoder == "raw":
            return features
        # Rows: up, down, left, right. Columns: blocked, toward fruit, heading.
        vertical, horizontal = features[4:6]
        records = np.column_stack((features[:4], [vertical, -vertical, -horizontal, horizontal],
                                   np.arange(4) == features[6]))
        if self.encoder == "directions":
            return np.concatenate((features, records.ravel()))
        scores = records @ self.scorer
        weights = np.exp(scores - scores.max())
        return np.concatenate((features, weights / weights.sum()))

    # prend une liste de features et renvoie le vecteur de sortie (un réel par classe)
    def compute(self, features):
        self.layers[0].outputs = self.encode(features)
        for i in range(1, len(self.layers)):
            layer = self.layers[i]
            state = self.layers[i - 1].outputs
            for _ in range(self.middle_passes if i == 2 else 1):
                layer.compute(state)
                if self.residual and 1 < i < len(self.layers) - 1:
                    layer.outputs = state + 0.5 * (layer.outputs - 0.5)
                state = layer.outputs
        return self.layers[-1].outputs

    def load(self, filename):
        with open(filename, "r") as file:
            lines = file.readlines()
            sizes, *options = lines[0].strip().split(";")
            options = dict(option.split("=") for option in options)
            self.__init__([int(size) for size in sizes.split()],
                          int(options.get("passes", 1)), options.get("residual") == "1",
                          options.get("encoder", "raw"), options.get("normalized_distance") == "1")
            idx = 1
            for layer in self.layers[1:]:
                layer.bias = np.array(
                    [float(size) for size in lines[idx][:-1].split(" ")]
                )
                idx += 1
                for i in range(layer.size):
                    layer.weights[i] = np.array(
                        [float(size) for size in lines[idx][:-1].split(" ")]
                    )
                    idx += 1
            if self.scorer is not None:
                weights = [float(value) for value in lines[idx].split()]
                if len(weights) != self.scorer.size:
                    raise ValueError("Invalid attention scorer in checkpoint")
                self.scorer[:] = weights

    def save(self, filename):
        with open(filename, "w") as file:
            suffix = f";passes={self.middle_passes}" if self.middle_passes > 1 else ""
            if self.residual:
                suffix += ";residual=1"
            if self.encoder != "raw":
                suffix += f";encoder={self.encoder}"
            if self.normalized_distance:
                suffix += ";normalized_distance=1"
            file.write(" ".join([str(layer.size) for layer in self.layers]) + suffix + "\n")
            for layer in self.layers[1:]:
                file.write(" ".join([str(bias) for bias in layer.bias]) + "\n")
                for weights in layer.weights:
                    file.write(" ".join([str(weight) for weight in weights]) + "\n")
            if self.scorer is not None:
                file.write(" ".join(map(str, self.scorer)) + "\n")
