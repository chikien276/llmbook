from math import exp, log, prod


def softmax(scores):
    peak = max(scores)
    mass = [exp(s - peak) for s in scores]
    total = sum(mass)
    return [m / total for m in mass]


def cross_entropy(data, model):
    return -sum(q * log(p) for q, p in zip(data, model, strict=True) if q)


def evaluate(batches):
    cost = count = 0
    for batch in batches:
        for scores, target in batch:
            if target == -100:
                continue
            peak = max(scores)
            cost += log(sum(exp(s - peak) for s in scores)) + (peak - scores[target])
            count += 1
    if not count:
        raise ValueError("No scored targets")
    return cost / count


def example():
    q = [0.75, 0.25]
    p = softmax([log(2), 0])
    shares = [p[i] for i in [0, 0, 0, 1]]
    loss = cross_entropy(q, p)
    return p, prod(shares), cross_entropy(q, q), loss, exp(loss)


if __name__ == "__main__":
    print("shares, likelihood, entropy, cross-entropy, perplexity")
    print(example())
    print("uniform costs", log(4096), log(8192))
    print("uneven batches", evaluate([ [([log(2), 0], 0)] * 3, [([log(2), 0], 1)] ]))
