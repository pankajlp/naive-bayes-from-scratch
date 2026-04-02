import numpy as np

class NaiveBayes:

    def fit(self, X, y):
        self.classes = np.unique(y)

        self.mean = {}
        self.var = {}
        self.priors = {}

        for c in self.classes:
            X_c = X[y == c]

            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0)
            self.priors[c] = X_c.shape[0] / X.shape[0]

    def predict(self, X):
        return np.array([self._predict(x) for x in X])

    def _predict(self, x):
        posteriors = []

        for c in self.classes:
            prior = np.log(self.priors[c])
            likelihood = np.sum(self._log_gaussian(x, self.mean[c], self.var[c]))

            posterior = prior + likelihood
            posteriors.append(posterior)

        return self.classes[np.argmax(posteriors)]

    def _log_gaussian(self, x, mean, var):
        eps = 1e-6  # avoid division by zero
        return -0.5 * np.log(2 * np.pi * var + eps) - ((x - mean) ** 2) / (2 * var + eps)