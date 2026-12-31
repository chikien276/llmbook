from math import exp, log, sqrt


def read():
    x = [2, 3, 4]
    total, product = 0, 1
    for value in x:
        total += value
        product *= value

    # Two possible next tokens, with the second observed.
    p = [0.25, 0.75]
    loss = -sum(y * log(prob) for y, prob in zip([0, 1], p))

    # A query reads two keys, then mixes two scalar values.
    scores = [sum(a*b for a, b in zip([1, 0, 0, 0], key)) / sqrt(4)
              for key in [[0, 0, 0, 0], [2, 0, 0, 0]]]
    weights = [exp(s) / sum(map(exp, scores)) for s in scores]
    mix = sum(w*v for w, v in zip(weights, [2, 6]))

    w, g, rate, decay = 2., 4., 0.1, 0.01
    b1, b2, eps = 0.9, 0.999, 1e-8
    m = (1-b1)*g
    v = (1-b2)*g**2
    direction = (m/(1-b1)) / (sqrt(v/(1-b2)) + eps)
    updated = (1-rate*decay)*w - rate*direction
    return total, product, loss, scores, weights, mix, m, v, updated


if __name__ == "__main__":
    print(read())
