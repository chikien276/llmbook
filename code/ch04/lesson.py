"""Scalar reverse-mode differentiation; no third-party imports."""
from math import exp, log


class Value:
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(
            self.data * other.data,
            ((self, other.data), (other, self.data)),
        )

    def exp(self):
        result = exp(self.data)
        return Value(result, ((self, result),))

    def log(self):
        return Value(log(self.data), ((self, 1.0 / self.data),))

    def backward(self):
        order = []
        seen = set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        # This engine computes a fresh gradient on each call.
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.parents:
                parent.grad += node.grad * slope


def square_loss(w):
    residual = w * 3 + w + (-7)
    return residual * residual


def finite_difference(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def cross_entropy(scores, target):
    # Treat the maximum as a constant shift. The loss is shift invariant.
    peak = max(z.data for z in scores)
    mass = sum(((z + (-peak)).exp() for z in scores), Value(0))
    return mass.log() + (scores[target] * (-1) + peak)


def softmax_gradient(scores, target):
    peak = max(scores)
    mass = [exp(z - peak) for z in scores]
    total = sum(mass)
    return [m / total - (i == target) for i, m in enumerate(mass)]


def example():
    w = Value(2)
    loss = square_loss(w)
    loss.backward()
    updated = w.data - 0.05 * w.grad
    return loss.data, w.grad, updated, square_loss(updated)


def logit_example():
    values = [Value(log(2)), Value(0), Value(0)]
    loss = cross_entropy(values, 1)
    loss.backward()
    return loss.data, [v.grad for v in values]


if __name__ == "__main__":
    print("loss, weight gradient, updated weight, new loss", example())
    print("finite difference", finite_difference(square_loss, 2))
    scores = [log(2), 0, 0]
    print("loss and logit gradients", logit_example())
    print("probability minus target", softmax_gradient(scores, 1))
    print("finite differences", [
        finite_difference(
            lambda z: cross_entropy(
                [Value(z if j == i else s) for j, s in enumerate(scores)], 1
            ).data,
            scores[i],
        )
        for i in range(len(scores))
    ])
