import numpy as np
from discr import Abar1, Abar2, Abar3, bbar, cbar


def simulate_mode(
    Abar,
    bbar,
    cbar,
    mode_label,
    steps=400,  # увеличено до 400
    u_min=-1.0,
    u_max=1.0,
    y_limit=10000.0,
    x_limit=50000.0,
    noise_process=0.001,  # ско процессного шума
    noise_measure=0.01,  # ско измерительного шума
    eps=1e-6,  # защита от деления на 0
):
    """
    Генерирует данные для одного фиксированного режима.
    """
    n_ext = Abar.shape[0]
    # случайное начальное состояние
    x = np.random.uniform(-0.5, 0.5, size=(n_ext, 1))

    y_history = []
    u_history = []

    X_data = []
    y_data = []

    for k in range(steps):
        u = np.random.uniform(u_min, u_max)

        # истинный выход без шума
        y_true = (cbar @ x).item()
        # добавляем измерительный шум
        y = y_true + np.random.normal(0, noise_measure)

        y_history.append(y)
        u_history.append(u)

        # проверка выхода за разумные пределы
        if np.max(np.abs(x)) > x_limit or abs(y) > y_limit:
            break

        if k >= 2:
            # Опорное значение для относительных признаков
            base = abs(y_history[k - 2]) + eps

            # features = [
            #     y_history[k]   / base,   # текущее y относительно y[k-2]
            #     y_history[k-1] / base,
            #     y_history[k-2] / base,
            #     u_history[k],
            #     u_history[k-1],
            #     u_history[k-2],
            #     (y_history[k] - y_history[k-1]) / base,   # относительная дельта y
            #     (u_history[k] - u_history[k-1]),          # абсолютная дельта u
            # ]
            features = [
                y_history[k] / base,
                y_history[k - 1] / base,
                y_history[k - 2] / base,
                u_history[k],
                u_history[k - 1],
                u_history[k - 2],
                (y_history[k] - y_history[k - 1]) / base,
                (y_history[k - 1] - y_history[k - 2]) / base,
                u_history[k] - u_history[k - 1],
                u_history[k - 1] - u_history[k - 2],
                (y_history[k] - 2 * y_history[k - 1] + y_history[k - 2]) / base,
                y_history[k],
                y_history[k - 1],
                y_history[k - 2],
            ]

            # Дополнительная проверка на адекватность признаков
            if np.all(np.isfinite(features)) and max(abs(v) for v in features) < 10000:
                X_data.append(features)
                y_data.append(mode_label)

        # Динамика системы с возможным процессным шумом
        x_next = Abar @ x + bbar * u
        if noise_process > 0:
            x_next += np.random.normal(0, noise_process, size=x_next.shape)
        x = x_next

    return np.array(X_data, dtype=np.float32), np.array(y_data, dtype=np.int64)


# def build_dataset(steps_per_mode=400, trajectories_per_mode=200):
#     """
#     Собирает общий датасет из трёх режимов.
#     """
#     X_parts = []
#     y_parts = []

#     for _ in range(trajectories_per_mode):
#         # Небольшая вариация шумов для разных траекторий
#         noise_p = 0.001   # процессный шум (необязательный маленький)
#         noise_m = 0.01    # измерительный шум

#         X1, y1 = simulate_mode(Abar1, bbar, cbar, mode_label=0, steps=steps_per_mode,
#                                noise_process=noise_p, noise_measure=noise_m)
#         X2, y2 = simulate_mode(Abar2, bbar, cbar, mode_label=1, steps=steps_per_mode,
#                                noise_process=noise_p, noise_measure=noise_m)
#         X3, y3 = simulate_mode(Abar3, bbar, cbar, mode_label=2, steps=steps_per_mode,
#                                noise_process=noise_p, noise_measure=noise_m)

#         if len(X1) > 0:
#             X_parts.append(X1)
#             y_parts.append(y1)
#         if len(X2) > 0:
#             X_parts.append(X2)
#             y_parts.append(y2)
#         if len(X3) > 0:
#             X_parts.append(X3)
#             y_parts.append(y3)

#     X = np.vstack(X_parts)
#     y = np.concatenate(y_parts)

#     return X, y


# делаем split по траекториям, а не по отдельным точкам.
def build_dataset(steps_per_mode=400, trajectories_per_mode=200):
    X_parts = []
    y_parts = []
    group_parts = []

    group_id = 0

    for traj in range(trajectories_per_mode):
        noise_p = 0.001
        noise_m = 0.01

        modes = [
            (Abar1, 0),
            (Abar2, 1),
            (Abar3, 2),
        ]

        for Abar, mode_label in modes:
            X_i, y_i = simulate_mode(
                Abar,
                bbar,
                cbar,
                mode_label=mode_label,
                steps=steps_per_mode,
                noise_process=noise_p,
                noise_measure=noise_m,
            )

            if len(X_i) > 0:
                X_parts.append(X_i)
                y_parts.append(y_i)

                groups_i = np.full(len(y_i), group_id)
                group_parts.append(groups_i)

                group_id += 1

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)

    return (
        X,
        y,
        groups,
    )  # the dataset now return groups к какой траектории относится каждая строка


if __name__ == "__main__":
    X, y = build_dataset(steps_per_mode=400, trajectories_per_mode=200)
    print("Форма X:", X.shape)
    print("Форма y:", y.shape)
    print("Распределение классов:", np.bincount(y))
