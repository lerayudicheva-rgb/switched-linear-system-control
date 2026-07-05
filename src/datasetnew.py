import numpy as np
from discr import Abar1, Abar2, Abar3, bbar, cbar

def simulate_mode(
    Abar,
    bbar,
    cbar,
    mode_label,
    steps=200,
    u_min=-1.0,      # ИСПРАВЛЕНО: было -0.1
    u_max=1.0,       # ИСПРАВЛЕНО: было 0.1
    y_limit=10000.0, # ИСПРАВЛЕНО: было 100
    x_limit=50000.0, # ИСПРАВЛЕНО: было 1000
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
        
        y = (cbar @ x).item()
        
        y_history.append(y)
        u_history.append(u)
        
        # ИСПРАВЛЕНО: увеличили лимиты, чтобы не отбрасывать важные данные
        if np.max(np.abs(x)) > x_limit or abs(y) > y_limit:
            break
        
        if k >= 2:
            # ИСПРАВЛЕНО: убрали деление на y[k-2]
            # Теперь используем сырые значения + приращения
            features = [
                y_history[k],
                y_history[k - 1],
                y_history[k - 2],
                u_history[k],
                u_history[k - 1],
                u_history[k - 2],
                y_history[k] - y_history[k - 1],  # дельта y
                u_history[k] - u_history[k - 1],  # дельта u
            ]
            
            # ИСПРАВЛЕНО: увеличили порог и убрали деление
            if np.all(np.isfinite(features)) and max(abs(v) for v in features) < 10000:
                X_data.append(features)
                y_data.append(mode_label)
        
        x = Abar @ x + bbar * u
    
    return np.array(X_data, dtype=np.float32), np.array(y_data, dtype=np.int64)


def build_dataset(steps_per_mode=200, trajectories_per_mode=100):
    """
    Собирает общий датасет из трёх режимов.
    """
    X_parts = []
    y_parts = []
    
    for _ in range(trajectories_per_mode):
        X1, y1 = simulate_mode(Abar1, bbar, cbar, mode_label=0, steps=steps_per_mode)
        X2, y2 = simulate_mode(Abar2, bbar, cbar, mode_label=1, steps=steps_per_mode)
        X3, y3 = simulate_mode(Abar3, bbar, cbar, mode_label=2, steps=steps_per_mode)
        
        if len(X1) > 0:
            X_parts.append(X1)
            y_parts.append(y1)
        
        if len(X2) > 0:
            X_parts.append(X2)
            y_parts.append(y2)
        
        if len(X3) > 0:
            X_parts.append(X3)
            y_parts.append(y3)
    
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    
    return X, y


if __name__ == "__main__":
    X, y = build_dataset(steps_per_mode=200, trajectories_per_mode=100)
    print("Форма X:", X.shape)
    print("Форма y:", y.shape)
    print("Распределение классов:", np.bincount(y))