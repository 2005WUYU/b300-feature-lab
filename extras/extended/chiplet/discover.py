import numpy as np, sys

v = np.loadtxt(sys.argv[1] + "/sectors.csv", delimiter=",", skiprows=1).reshape(16, 2, 16384, 7)
parity = (v[:, :, :, 5] / 48 > 500) ^ (v[:, :, :, 2] != v[:, :, :, 1])
p = np.mean(parity, axis=(0, 1))
print("disagree", np.mean(parity != (p > 0.5)), "flip", p.mean())
s = np.flatnonzero(((p[:-1] > 0.5) != (p[1:] > 0.5))) + 1
print("boundaries", len(s), s[:30] * 128)
print("bits", [(i, p[1 << i]) for i in range(14)])
print("line", np.mean(parity.astype(float), axis=(0, 1))[:80])
