import numpy as np
from scipy.linalg import expm
from scipy.signal import ss2tf, tf2ss


# =========================================================
# БАЗОВЫЕ ПАРАМЕТРЫ СИСТЕМЫ
# =========================================================

T = 0.02  # период дискретизации
theta = 0.06  # задержка управления
l = int(theta / T)  # число дискретных шагов задержки

n = 3  # размерность исходного состояния x
n_ext = n + l  # размерность расширенного состояния

b = np.array([[1.0], [1.0], [1.0]])  # вектор управления
c = np.array([[1.0, 1.0, 1.0]])  # y = x1 + x2 + x3


# =========================================================
# МАТРИЦЫ ТРЁХ РЕЖИМОВ
# =========================================================

A1 = np.array([
    [2, 1, 0],
    [0, -1, 1],
    [0, 0, -3]
], dtype=float)

A2 = np.array([
    [1, 1, 0],
    [0, 1, 1],
    [0, 0, -3]
], dtype=float)

A3 = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [-6, -11, 6]
], dtype=float)

A_list = [A1, A2, A3]

# Проверяем устойчивость непрерывных систем
for i, A in enumerate([A1, A2, A3], start=1):
    eigvals = np.linalg.eigvals(A)
    print(f"A{i} eigenvalues =", eigvals)
    print("max real part =", np.max(np.real(eigvals)))

# =========================================================
# ФУНКЦИИ
# =========================================================


def compute_Ahat_bhat(A, b, T):
    """
    Точная дискретизация:
      x[k+1] = A_hat x[k] + b_hat u[k]
    """
    n_local = A.shape[0]

    M = np.zeros((n_local + 1, n_local + 1))
    M[:n_local, :n_local] = A
    M[:n_local, n_local:] = b

    EM = expm(M * T)

    A_hat = EM[:n_local, :n_local]
    b_hat = EM[:n_local, n_local:]

    return A_hat, b_hat


def build_Abar_bbar_cbar(A_hat, b_hat, c, l):
    """
    Построение расширенной модели с памятью по управлению.
    """
    n_local = A_hat.shape[0]
    n_ext_local = n_local + l

    Abar = np.zeros((n_ext_local, n_ext_local))
    bbar = np.zeros((n_ext_local, 1))

    # Верхний левый блок
    Abar[:n_local, :n_local] = A_hat

    # b_hat идёт в последний столбец блока памяти
    Abar[:n_local, n_local + (l - 1)] = b_hat.reshape(-1)

    # Вход в первую ячейку памяти
    bbar[n_local, 0] = 1.0

    # Сдвиг памяти управления
    for j in range(1, l):
        Abar[n_local + j, n_local + (j - 1)] = 1.0

    # Расширенный выход
    cbar = np.hstack([c, np.zeros((1, l))])

    return Abar, bbar, cbar


def trim_leading_zeros(poly, tol=1e-12):
    poly = np.array(poly, dtype=float).flatten()
    i = 0
    while i < len(poly) - 1 and abs(poly[i]) < tol:
        i += 1
    return poly[i:]


def get_transfer_function(Abar, bbar, cbar, d=0.0):
    """
    Получает коэффициенты числителя и знаменателя передаточной функции:
      W(z) = beta(z) / alpha(z)
    """
    num, den = ss2tf(Abar, bbar, cbar, d)
    beta = trim_leading_zeros(num[0])
    alpha = trim_leading_zeros(den)
    return beta, alpha


def poly_to_string(coeffs, var="z", precision=6):
    coeffs = np.array(coeffs, dtype=float).flatten()
    degree = len(coeffs) - 1
    terms = []

    for i, a in enumerate(coeffs):
        power = degree - i
        if abs(a) < 1e-12:
            continue

        a_rounded = round(float(a), precision)

        if power == 0:
            term = f"{a_rounded}"
        elif power == 1:
            if abs(a_rounded - 1.0) < 1e-12:
                term = f"{var}"
            elif abs(a_rounded + 1.0) < 1e-12:
                term = f"-{var}"
            else:
                term = f"{a_rounded}*{var}"
        else:
            if abs(a_rounded - 1.0) < 1e-12:
                term = f"{var}^{power}"
            elif abs(a_rounded + 1.0) < 1e-12:
                term = f"-{var}^{power}"
            else:
                term = f"{a_rounded}*{var}^{power}"

        terms.append(term)

    if not terms:
        return "0"

    result = terms[0]
    for term in terms[1:]:
        if term.startswith("-"):
            result += " - " + term[1:]
        else:
            result += " + " + term

    return result


def poly_degree(coeffs, tol=1e-12):
    coeffs = np.array(coeffs, dtype=float).flatten()
    for i, a in enumerate(coeffs):
        if abs(a) > tol:
            return len(coeffs) - 1 - i
    return 0


def solve_polynomial_regulator_with_phi(alpha, beta, a=0.5):
    """
    Решает уравнение Диофанта:
        alpha(z) q(z) + beta(z) p(z) = phi(z),
    где
        phi(z) = (z - a)^(2k - 1)
    """
    alpha = np.array(alpha, dtype=float).flatten()
    beta = np.array(beta, dtype=float).flatten()

    k = poly_degree(alpha)
    phi = np.poly([a] * (2 * k - 1))

    # Базовый q(z) = z^(k-1)
    q_base = np.zeros(k)
    q_base[0] = 1.0

    lhs_base = np.convolve(alpha, q_base)

    lhs_base_pad = np.zeros(len(phi))
    lhs_base_pad[-len(lhs_base) :] = lhs_base

    columns = []

    # Неизвестные коэффициенты p(z)
    for j in range(k):
        p_basis = np.zeros(k)
        p_basis[j] = 1.0
        col = np.convolve(beta, p_basis)

        padded = np.zeros(len(phi))
        padded[-len(col) :] = col
        columns.append(padded)

    # Неизвестные коэффициенты q(z), кроме старшего
    for j in range(1, k):
        q_basis = np.zeros(k)
        q_basis[j] = 1.0
        col = np.convolve(alpha, q_basis)

        padded = np.zeros(len(phi))
        padded[-len(col) :] = col
        columns.append(padded)

    M = np.column_stack(columns)
    rhs = phi - lhs_base_pad

    M_reduced = M[1:, :]
    rhs_reduced = rhs[1:]

    x = np.linalg.solve(M_reduced, rhs_reduced)

    p = x[:k]
    q_tail = x[k:]
    q = np.concatenate(([1.0], q_tail))

    return p, q, phi


def check_diophantine(alpha, beta, p, q, phi, name=""):
    lhs = np.polyadd(np.convolve(alpha, q), np.convolve(beta, p))

    m = max(len(lhs), len(phi))
    lhs_pad = np.pad(lhs, (m - len(lhs), 0))
    phi_pad = np.pad(phi, (m - len(phi), 0))

    err = lhs_pad - phi_pad

    print(f"\nПроверка для {name}")
    print("LHS =", lhs_pad)
    print("phi =", phi_pad)
    print("max |error| =", np.max(np.abs(err)))


def build_closed_loop_system(Abar, bbar, cbar, p, q, feedback_sign=-1):
    """
    Строит матрицу замкнутой системы.
    """
    p = np.array(p, dtype=float).flatten()
    q = np.array(q, dtype=float).flatten()

    Ar, Br, Cr, Dr = tf2ss(p, q)

    Br = np.array(Br, dtype=float)
    Cr = np.array(Cr, dtype=float)
    Dr = np.array(Dr, dtype=float)

    if np.size(Dr) == 1:
        Dr_scalar = float(np.array(Dr).reshape(-1)[0])
    else:
        Dr_scalar = float(Dr)

    A11 = Abar + feedback_sign * (bbar @ cbar) * Dr_scalar
    A12 = feedback_sign * (bbar @ Cr)
    A21 = Br @ cbar
    A22 = Ar

    Acl = np.block([[A11, A12], [A21, A22]])

    return Acl, Ar, Br, Cr, Dr_scalar


def check_closed_loop_stability(Acl, name=""):
    eigvals = np.linalg.eigvals(Acl)
    radii = np.abs(eigvals)
    rho = np.max(radii)

    print(f"\n{name}")
    print("Собственные значения замкнутой системы:")
    print(eigvals)
    print("Максимальный модуль =", rho)

    if rho < 1:
        print("=> Дискретная замкнутая система устойчива")
    else:
        print("=> Дискретная замкнутая система НЕустойчива")

    return eigvals, rho


def simulate_closed_loop(Acl, cbar, steps=60, x0_obj=None, x0_reg=None):
    n_obj = cbar.shape[1]
    n_total = Acl.shape[0]
    n_reg = n_total - n_obj

    if x0_obj is None:
        x0_obj = np.array([1.0, 0.5, -0.5, 0.0, 0.0, 0.0])
    if x0_reg is None:
        x0_reg = np.zeros(n_reg)

    z0 = np.concatenate([x0_obj, x0_reg])

    Z_hist = np.zeros((steps + 1, n_total))
    X_obj_hist = np.zeros((steps + 1, n_obj))
    Y_hist = np.zeros(steps + 1)

    Z_hist[0] = z0
    X_obj_hist[0] = z0[:n_obj]
    Y_hist[0] = (cbar @ X_obj_hist[0].reshape(-1, 1)).item()

    for k in range(steps):
        Z_hist[k + 1] = Acl @ Z_hist[k]
        X_obj_hist[k + 1] = Z_hist[k + 1][:n_obj]
        Y_hist[k + 1] = (cbar @ X_obj_hist[k + 1].reshape(-1, 1)).item()

    return X_obj_hist, Y_hist


def plot_states_and_output(X_obj_hist, Y_hist, mode_name="", file_prefix="mode"):
    import matplotlib.pyplot as plt

    k = np.arange(X_obj_hist.shape[0])

    # График состояний
    plt.figure(figsize=(10, 6))
    for i in range(3):
        plt.plot(k, X_obj_hist[:, i], label=f"x{i+1}[k]")
    plt.xlabel("k")
    plt.ylabel("Состояния")
    plt.title(f"{mode_name}: векторы состояния")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{file_prefix}_states.png", dpi=300, bbox_inches="tight")
    plt.show()

    # График выхода
    plt.figure(figsize=(10, 5))
    plt.plot(k, Y_hist, label="y[k]")
    plt.xlabel("k")
    plt.ylabel("Выход")
    plt.title(f"{mode_name}: выход")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{file_prefix}_output.png", dpi=300, bbox_inches="tight")
    plt.show()


# =========================================================
# ЭТИ ВЫЧИСЛЕНИЯ ДОЛЖНЫ БЫТЬ ДОСТУПНЫ ДЛЯ IMPORT
# =========================================================

A1_hat, b1_hat = compute_Ahat_bhat(A1, b, T)
A2_hat, b2_hat = compute_Ahat_bhat(A2, b, T)
A3_hat, b3_hat = compute_Ahat_bhat(A3, b, T)

Abar1, bbar, cbar = build_Abar_bbar_cbar(A1_hat, b1_hat, c, l)
Abar2, _, _ = build_Abar_bbar_cbar(A2_hat, b2_hat, c, l)
Abar3, _, _ = build_Abar_bbar_cbar(A3_hat, b3_hat, c, l)

beta1, alpha1 = get_transfer_function(Abar1, bbar, cbar)
beta2, alpha2 = get_transfer_function(Abar2, bbar, cbar)
beta3, alpha3 = get_transfer_function(Abar3, bbar, cbar)

p1_new, q1_new, phi1_new = solve_polynomial_regulator_with_phi(alpha1, beta1, a=0.75)
p2_new, q2_new, phi2_new = solve_polynomial_regulator_with_phi(alpha2, beta2, a=0.75)
p3_new, q3_new, phi3_new = solve_polynomial_regulator_with_phi(alpha3, beta3, a=0.75)

Acl1_new, Ar1_new, Br1_new, Cr1_new, Dr1_new = build_closed_loop_system(
    Abar1, bbar, cbar, p1_new, q1_new, feedback_sign=-1
)
Acl2_new, Ar2_new, Br2_new, Cr2_new, Dr2_new = build_closed_loop_system(
    Abar2, bbar, cbar, p2_new, q2_new, feedback_sign=-1
)
Acl3_new, Ar3_new, Br3_new, Cr3_new, Dr3_new = build_closed_loop_system(
    Abar3, bbar, cbar, p3_new, q3_new, feedback_sign=-1
)


# =========================================================
# ВСЁ НИЖЕ ЗАПУСКАЕТСЯ ТОЛЬКО ПРИ python discr.py
# =========================================================

if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("l =", l)
    print("Размер расширенного состояния:", n_ext)

    print("A1_hat =\n", A1_hat)
    print("b1_hat =\n", b1_hat)

    print("A2_hat =\n", A2_hat)
    print("b2_hat =\n", b2_hat)

    print("A3_hat =\n", A3_hat)
    print("b3_hat =\n", b3_hat)

    with open("discretization_results_example2.txt", "w", encoding="utf-8") as f:
        f.write("Discretization results\n")
        f.write("=======================\n\n")

        f.write("A1_hat =\n")
        f.write(np.array2string(A1_hat, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("b1_hat =\n")
        f.write(np.array2string(b1_hat, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("A2_hat =\n")
        f.write(np.array2string(A2_hat, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("b2_hat =\n")
        f.write(np.array2string(b2_hat, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("A3_hat =\n")
        f.write(np.array2string(A3_hat, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("b3_hat =\n")
        f.write(np.array2string(b3_hat, precision=6, suppress_small=True))
        f.write("\n\n")

    print("Matrices saved to discretization_results.txt")

    print("\nAbar1 shape:", Abar1.shape)
    print("bbar shape:", bbar.shape)
    print("cbar shape:", cbar.shape)

    with open(
        "discretization_results_extended_example2.txt", "w", encoding="utf-8"
    ) as f:
        f.write("Extended discretization results (formula (5))\n")
        f.write(f"T = {T}, theta = {theta}, l = {l}, n = {n}, n_ext = {n_ext}\n\n")

        f.write("Abar1 =\n")
        f.write(np.array2string(Abar1, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("Abar2 =\n")
        f.write(np.array2string(Abar2, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("Abar3 =\n")
        f.write(np.array2string(Abar3, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("bbar =\n")
        f.write(np.array2string(bbar, precision=6, suppress_small=True))
        f.write("\n\n")

        f.write("cbar =\n")
        f.write(np.array2string(cbar, precision=6, suppress_small=True))
        f.write("\n\n")

    print("Extended matrices saved to discretization_results_extended.txt")

    print("\nПередаточная функция W1(z):")
    print("beta1 =", beta1)
    print("alpha1 =", alpha1)
    print("W1(z) =", f"({poly_to_string(beta1)}) / ({poly_to_string(alpha1)})")

    print("\nПередаточная функция W2(z):")
    print("beta2 =", beta2)
    print("alpha2 =", alpha2)
    print("W2(z) =", f"({poly_to_string(beta2)}) / ({poly_to_string(alpha2)})")

    print("\nПередаточная функция W3(z):")
    print("beta3 =", beta3)
    print("alpha3 =", alpha3)
    print("W3(z) =", f"({poly_to_string(beta3)}) / ({poly_to_string(alpha3)})")

    with open("transfer_functions_example2.txt", "w", encoding="utf-8") as f:
        f.write("Discrete transfer functions of extended systems\n")
        f.write("=============================================\n\n")

        f.write("W1(z):\n")
        f.write(
            "beta1 = " + np.array2string(beta1, precision=6, suppress_small=True) + "\n"
        )
        f.write(
            "alpha1 = "
            + np.array2string(alpha1, precision=6, suppress_small=True)
            + "\n"
        )
        f.write(
            "W1(z) = ("
            + poly_to_string(beta1)
            + ") / ("
            + poly_to_string(alpha1)
            + ")\n\n"
        )

        f.write("W2(z):\n")
        f.write(
            "beta2 = " + np.array2string(beta2, precision=6, suppress_small=True) + "\n"
        )
        f.write(
            "alpha2 = "
            + np.array2string(alpha2, precision=6, suppress_small=True)
            + "\n"
        )
        f.write(
            "W2(z) = ("
            + poly_to_string(beta2)
            + ") / ("
            + poly_to_string(alpha2)
            + ")\n\n"
        )

        f.write("W3(z):\n")
        f.write(
            "beta3 = " + np.array2string(beta3, precision=6, suppress_small=True) + "\n"
        )
        f.write(
            "alpha3 = "
            + np.array2string(alpha3, precision=6, suppress_small=True)
            + "\n"
        )
        f.write(
            "W3(z) = ("
            + poly_to_string(beta3)
            + ") / ("
            + poly_to_string(alpha3)
            + ")\n\n"
        )

    print("Transfer functions saved to transfer_functions.txt")

    print("\nНовый регулятор для режима 1")
    print("phi1_new(z) =", poly_to_string(phi1_new))
    print("p1_new(z)   =", poly_to_string(p1_new))
    print("q1_new(z)   =", poly_to_string(q1_new))
    print(
        "R1_new(z)   = ("
        + poly_to_string(p1_new)
        + ") / ("
        + poly_to_string(q1_new)
        + ")"
    )

    print("\nНовый регулятор для режима 2")
    print("phi2_new(z) =", poly_to_string(phi2_new))
    print("p2_new(z)   =", poly_to_string(p2_new))
    print("q2_new(z)   =", poly_to_string(q2_new))
    print(
        "R2_new(z)   = ("
        + poly_to_string(p2_new)
        + ") / ("
        + poly_to_string(q2_new)
        + ")"
    )

    print("\nНовый регулятор для режима 3")
    print("phi3_new(z) =", poly_to_string(phi3_new))
    print("p3_new(z)   =", poly_to_string(p3_new))
    print("q3_new(z)   =", poly_to_string(q3_new))
    print(
        "R3_new(z)   = ("
        + poly_to_string(p3_new)
        + ") / ("
        + poly_to_string(q3_new)
        + ")"
    )

    check_diophantine(alpha1, beta1, p1_new, q1_new, phi1_new, "Mode 1, new phi")
    check_diophantine(alpha2, beta2, p2_new, q2_new, phi2_new, "Mode 2, new phi")
    check_diophantine(alpha3, beta3, p3_new, q3_new, phi3_new, "Mode 3, new phi")

    with open("new_regulators_example2.txt", "w", encoding="utf-8") as f:
        f.write("New polynomial stabilization regulators\n")
        f.write("======================================\n\n")

        f.write("Новый регулятор для режима 1\n")
        f.write("phi1_new(z) = " + poly_to_string(phi1_new) + "\n")
        f.write("p1_new(z)   = " + poly_to_string(p1_new) + "\n")
        f.write("q1_new(z)   = " + poly_to_string(q1_new) + "\n")
        f.write(
            "R1_new(z)   = ("
            + poly_to_string(p1_new)
            + ") / ("
            + poly_to_string(q1_new)
            + ")\n\n"
        )

        f.write("Новый регулятор для режима 2\n")
        f.write("phi2_new(z) = " + poly_to_string(phi2_new) + "\n")
        f.write("p2_new(z)   = " + poly_to_string(p2_new) + "\n")
        f.write("q2_new(z)   = " + poly_to_string(q2_new) + "\n")
        f.write(
            "R2_new(z)   = ("
            + poly_to_string(p2_new)
            + ") / ("
            + poly_to_string(q2_new)
            + ")\n\n"
        )

        f.write("Новый регулятор для режима 3\n")
        f.write("phi3_new(z) = " + poly_to_string(phi3_new) + "\n")
        f.write("p3_new(z)   = " + poly_to_string(p3_new) + "\n")
        f.write("q3_new(z)   = " + poly_to_string(q3_new) + "\n")
        f.write(
            "R3_new(z)   = ("
            + poly_to_string(p3_new)
            + ") / ("
            + poly_to_string(q3_new)
            + ")\n\n"
        )

    print("New regulators saved to new_regulators.txt")

    eig1_new, rho1_new = check_closed_loop_stability(
        Acl1_new, "Замкнутая система, режим 1, новый phi"
    )
    eig2_new, rho2_new = check_closed_loop_stability(
        Acl2_new, "Замкнутая система, режим 2, новый phi"
    )
    eig3_new, rho3_new = check_closed_loop_stability(
        Acl3_new, "Замкнутая система, режим 3, новый phi"
    )

    with open("closed_loop_results_example2.txt", "w", encoding="utf-8") as f:
        f.write("Closed-loop system stability results\n")
        f.write("===================================\n\n")

        f.write("Замкнутая система, режим 1, новый phi\n")
        f.write("Собственные значения:\n")
        f.write(np.array2string(eig1_new, precision=6, suppress_small=True))
        f.write("\n")
        f.write(f"Максимальный модуль = {rho1_new}\n")
        f.write(
            "=> Дискретная замкнутая система устойчива\n\n"
            if rho1_new < 1
            else "=> Дискретная замкнутая система НЕустойчива\n\n"
        )

        f.write("Замкнутая система, режим 2, новый phi\n")
        f.write("Собственные значения:\n")
        f.write(np.array2string(eig2_new, precision=6, suppress_small=True))
        f.write("\n")
        f.write(f"Максимальный модуль = {rho2_new}\n")
        f.write(
            "=> Дискретная замкнутая система устойчива\n\n"
            if rho2_new < 1
            else "=> Дискретная замкнутая система НЕустойчива\n\n"
        )

        f.write("Замкнутая система, режим 3, новый phi\n")
        f.write("Собственные значения:\n")
        f.write(np.array2string(eig3_new, precision=6, suppress_small=True))
        f.write("\n")
        f.write(f"Максимальный модуль = {rho3_new}\n")
        f.write(
            "=> Дискретная замкнутая система устойчива\n\n"
            if rho3_new < 1
            else "=> Дискретная замкнутая система НЕустойчива\n\n"
        )

    print("Closed-loop results saved to closed_loop_results.txt")

    X1_hist, Y1_hist = simulate_closed_loop(Acl1_new, cbar, steps=60)
    X2_hist, Y2_hist = simulate_closed_loop(Acl2_new, cbar, steps=60)
    X3_hist, Y3_hist = simulate_closed_loop(Acl3_new, cbar, steps=60)

    plot_states_and_output(X1_hist, Y1_hist, "Режим 1", "mode1")
    plot_states_and_output(X2_hist, Y2_hist, "Режим 2", "mode2")
    plot_states_and_output(X3_hist, Y3_hist, "Режим 3", "mode3")
  