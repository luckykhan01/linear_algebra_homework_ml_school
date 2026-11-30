import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

A = plt.imread("sls.jpeg").mean(axis=2)
m, n = A.shape

U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("first 10 singular values:", np.round(s[:10], 3))

plt.figure()
plt.semilogy(np.arange(1, len(s) + 1), s, "o-", markersize=3)
plt.xlabel("i")
plt.ylabel("sigma_i (log scale)")
plt.title("singular values of a")
plt.grid(True)
plt.show()

ks = [1, 5, 20, 50]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 3.5))
axes[0].imshow(A, cmap="gray")
axes[0].set_title("original")

for ax, k in zip(axes[1:], ks):
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

    err = np.linalg.norm(A - A_k)
    theory = np.sqrt(np.sum(s[k:] ** 2))
    ratio = k * (m + n + 1) / (m * n)

    print(f"k={k:2d}: ||a-a_k||_f = {err:.6f}, "
          f"sqrt(sum sigma^2) = {theory:.6f}, storage ratio = {ratio:.4f}")

    ax.imshow(A_k, cmap="gray")
    ax.set_title(f"k = {k}, ratio = {ratio:.3f}")

for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()

print("||a||_2 =", np.linalg.norm(A, 2), " sigma_1 =", s[0])
print("||a||_f^2 =", np.linalg.norm(A) ** 2, " sum sigma_i^2 =", np.sum(s ** 2))
print("equal:", np.isclose(np.linalg.norm(A, 2), s[0]),
      np.isclose(np.linalg.norm(A) ** 2, np.sum(s ** 2)))
