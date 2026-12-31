from math import sqrt

import torch


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def cosine(a, b):
    return dot(a, b) / sqrt(dot(a, a)*dot(b, b))


def project(rows, weights):
    return [[dot(row, w) for w in weights] for row in rows]


def layouts():
    x = torch.arange(2*3*20).view(2, 3, 20)
    split = x.view(2, 3, 4, 5)
    heads = split.transpose(1, 2)
    wrong = x.view(2, 4, 3, 5)
    packed = heads.contiguous()
    merged = packed.transpose(1, 2).contiguous().view(2, 3, 20)
    return x, heads, wrong, merged


def offsets():
    x = torch.zeros(2, 3, 5)
    offset = torch.arange(3*5.).view(3, 5)
    return x + offset, x + offset[:, :1]


if __name__ == "__main__":
    rows = [[3, 4, 0], [1, 2, 1]]
    weights = [[1, 0, 2], [0, 1, -1], [1, 1, 1], [2, 0, 0]]
    print(project(rows, weights))
    print(dot([3, 4], [6, 8]), cosine([3, 4], [6, 8]))
    x, heads, wrong, merged = layouts()
    print(heads.shape, heads.stride(), heads[0, 1, 0], wrong[0, 1, 0])
    print("round trip", torch.equal(x, merged))
    print("feature offsets", offsets()[0][0])
