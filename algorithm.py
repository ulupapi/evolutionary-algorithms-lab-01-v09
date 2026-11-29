"""Вещественный генетический алгоритм и случайная выборка."""
import numpy as np


def dixon_price(population):
    first = (population[:, 0] - 1.0) ** 2
    residuals = 2.0 * population[:, 1:] ** 2 - population[:, :-1]
    weights = np.arange(2, population.shape[1] + 1)
    return first + (residuals**2 * weights).sum(axis=1)


def reflect(points, low, high):
    width = high - low
    folded = (points - low) % (2.0 * width)
    return low + np.minimum(folded, 2.0 * width - folded)


def select(fitness, count, tournament, rng):
    candidates = rng.integers(len(fitness), size=(count, tournament))
    winners = np.argmin(fitness[candidates], axis=1)
    return candidates[np.arange(count), winners]


def blx_alpha(first, second, probability, alpha, rng):
    lower = np.minimum(first, second)
    upper = np.maximum(first, second)
    padding = alpha * (upper - lower)
    sampled = rng.uniform(lower - padding, upper + padding)
    use_crossover = rng.random((len(first), 1)) < probability
    return np.where(use_crossover, sampled, first)


def run_ga(settings, sigma_start, seed):
    rng = np.random.default_rng(seed)
    size, elite, dimension = (settings[key] for key in ("population", "elite", "dimension"))
    low, high = settings["bounds"]
    generations = settings["generations"]
    children_count = size - elite
    population = rng.uniform(low, high, (size, dimension))
    fitness = dixon_price(population)
    history = [float(fitness.min())]

    for generation in range(1, generations + 1):
        parent_a = select(fitness, children_count, settings["tournament"], rng)
        parent_b = select(fitness, children_count, settings["tournament"], rng)
        children = blx_alpha(
            population[parent_a], population[parent_b],
            settings["crossover_probability"], settings["blx_alpha"], rng,
        )
        progress = (generation - 1) / max(1, generations - 1)
        scale = sigma_start * (settings["sigma_final"] / sigma_start) ** progress
        change = rng.random(children.shape) < settings["mutation_probability"]
        children += change * rng.normal(0, scale * (high - low), size=children.shape)
        children = reflect(children, low, high)
        elite_indices = np.argsort(fitness, kind="stable")[:elite]
        population = np.concatenate((population[elite_indices], children))
        fitness = np.concatenate((fitness[elite_indices], dixon_price(children)))
        history.append(float(fitness.min()))

    best = int(np.argmin(fitness))
    return size + children_count * generations, history, population[best].tolist()


def run_random(settings, seed):
    rng = np.random.default_rng(seed)
    size, elite, dimension = (settings[key] for key in ("population", "elite", "dimension"))
    low, high = settings["bounds"]
    best, best_value = None, float("inf")
    history = []
    for generation in range(settings["generations"] + 1):
        count = size if generation == 0 else size - elite
        points = rng.uniform(low, high, (count, dimension))
        values = dixon_price(points)
        index = int(np.argmin(values))
        if values[index] < best_value:
            best_value, best = float(values[index]), points[index].tolist()
        history.append(best_value)
    return size + (size - elite) * settings["generations"], history, best
