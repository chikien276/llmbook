from math import exp, log

words = ["rain", "sun"]
vectors = [(1, 0), (0, 1)]


def predict(x, weights):
    scores = [sum(a*b for a, b in zip(x, row)) for row in weights]
    masses = [exp(score) for score in scores]
    return [mass / sum(masses) for mass in masses]


def learn(text="rain sun", rate=1):
    current, target = [words.index(word) for word in text.split()]
    x = vectors[current]
    weights = [[0., 0.], [0., 0.]]
    before = predict(x, weights)
    for i, row in enumerate(weights):
        error = before[i] - int(i == target)
        for j, feature in enumerate(x):
            row[j] -= rate * error * feature
    after = predict(x, weights)
    return before, weights, after, -log(before[target]), -log(after[target])


if __name__ == "__main__":
    print("before, weights, after, old loss, new loss")
    print(learn())
