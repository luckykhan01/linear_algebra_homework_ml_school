import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

C = np.array([[3.0, 1.5], [1.5, 1.0]])
X = rng.multivariate_normal([2, -1], C, size=500)
N = X.shape[0]

Xc = X - X.mean(axis=0)

S = Xc.T @ Xc / N
lam, Q = np.linalg.eigh(S)
lam, Q = lam[::-1], Q[:, ::-1]

U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
V = Vt.T

print("eigenvalues of s:", lam)
print("sigma_i^2 / n:", s ** 2 / N)
print("lambda_i = sigma_i^2 / n:", np.allclose(lam, s ** 2 / N))
print("|q_i^t v_i| (should be 1):", np.abs(np.sum(Q * V, axis=0)))

lamC, QC = np.linalg.eigh(C)
lamC, QC = lamC[::-1], QC[:, ::-1]
print("eigenvalues of c:", lamC)
print("eigenvectors of s:\n", Q)
print("eigenvectors of c:\n", QC)
print("|q_i^t qc_i| (close to 1):", np.abs(np.sum(Q * QC, axis=0)))

plt.figure(figsize=(6, 6))
plt.scatter(Xc[:, 0], Xc[:, 1], s=8, alpha=0.4, label="centered data")
for i, color in zip(range(2), ["red", "green"]):
    d = np.sqrt(lam[i]) * Q[:, i]
    plt.plot([-d[0], d[0]], [-d[1], d[1]], color=color, linewidth=3,
             label=f"pc{i+1}, sqrt(lambda) = {np.sqrt(lam[i]):.2f}")
plt.axis("equal")
plt.legend()
plt.title("data and principal directions")
plt.show()

explained = lam[0] / lam.sum()
print(f"variance explained by pc1: {explained:.4f} ({100 * explained:.1f}%)")

q1 = Q[:, 0]
z = Xc @ q1
X_proj = np.outer(z, q1)

plt.figure(figsize=(6, 6))
plt.scatter(Xc[:, 0], Xc[:, 1], s=8, alpha=0.3, label="data")
plt.scatter(X_proj[:, 0], X_proj[:, 1], s=8, color="red", label="projection onto pc1")
plt.axis("equal")
plt.legend()
plt.title("projection onto the first principal component")
plt.show()

err = np.mean(np.sum((Xc - X_proj) ** 2, axis=1))
print(f"average reconstruction error = {err:.6f}, lambda_2 = {lam[1]:.6f}, "
      f"equal: {np.isclose(err, lam[1])}")

X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
X10 = X10 + 0.05 * rng.normal(size=(500, 10))

X10c = X10 - X10.mean(axis=0)
S10 = X10c.T @ X10c / X10.shape[0]
lam10 = np.linalg.eigh(S10)[0][::-1]
print("10 eigenvalues:", np.round(lam10, 5))

plt.figure()
plt.semilogy(np.arange(1, 11), lam10, "o-")
plt.xlabel("i")
plt.ylabel("lambda_i (log scale)")
plt.title("eigenvalues of the covariance matrix (r^10)")
plt.grid(True)
plt.show()

print("variance explained by the first two components:", lam10[:2].sum() / lam10.sum())
