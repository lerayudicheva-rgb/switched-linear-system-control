import numpy as np

from discr import (
    Abar1, Abar2, Abar3,
    bbar, cbar,
    A1_hat, A2_hat, A3_hat,
    b1_hat, b2_hat, b3_hat,
    T, theta, l
)

print("T =", T)
print("theta =", theta)
print("l =", l)
print("theta / T =", theta / T)

assert abs(theta / T - l) < 1e-12, "Ошибка: theta/T не совпадает с l"


def check_one_mode(Abar, Ahat, bhat, name):
    n = 3

    # расширенное состояние:
    # x_ext = [x1, x2, x3, u[k-1], u[k-2], u[k-3]]
    x_ext = np.random.randn(6, 1)
    u_current = np.random.randn()

    # как считает Abar
    x_next_matrix = Abar @ x_ext + bbar * u_current

    # как должно быть вручную
    x = x_ext[:n]
    u_delay = x_ext[n + l - 1]   # u[k-l] = u[k-3]

    x_next_manual = np.zeros((6, 1))
    x_next_manual[:n] = Ahat @ x + bhat * u_delay

    # сдвиг памяти управления
    x_next_manual[n, 0] = u_current
    x_next_manual[n + 1, 0] = x_ext[n, 0]
    x_next_manual[n + 2, 0] = x_ext[n + 1, 0]

    err = np.max(np.abs(x_next_matrix - x_next_manual))

    print(f"{name}: max error =", err)


check_one_mode(Abar1, A1_hat, b1_hat, "Mode 1")
check_one_mode(Abar2, A2_hat, b2_hat, "Mode 2")
check_one_mode(Abar3, A3_hat, b3_hat, "Mode 3")