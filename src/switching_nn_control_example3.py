import torch
import numpy as np

from nn_model3 import ModeClassifier

from discr_example3 import (
    Abar1, Abar2, Abar3,
    bbar, cbar,
    Acl1_new, Acl2_new, Acl3_new,
    p1_new, q1_new,
    p2_new, q2_new,
    p3_new, q3_new
)
def select_closed_loop_matrix(mode_hat):
    if mode_hat == 0:
        return Acl1_new
    elif mode_hat == 1:
        return Acl2_new
    else:
        return Acl3_new
    
mean = np.load("mean.npy")
std = np.load("std.npy")

model = ModeClassifier(
    input_size=14,
    hidden_size=128,
    output_size=3
)


model.load_state_dict(
    torch.load("mode_classifier.pth")
)

model.eval()

print("Network loaded successfully")

def select_regulator(mode_hat):
    if mode_hat == 0:
        return p1_new, q1_new
    elif mode_hat == 1:
        return p2_new, q2_new
    else:
        return p3_new, q3_new
    

    
def build_features_online(y_history, u_history, k, eps=1e-6):
    """
    Строит 14 признаков для нейросети в момент k.
    Используется та же логика, что и в dataset3.py.
    """

    base = abs(y_history[k - 2]) + eps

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

    return np.array(features, dtype=np.float32)
def predict_mode(y_history, u_history, k):
    """
    Предсказывает режим системы по истории y и u.
    """

    features = build_features_online(y_history, u_history, k)

    # нормировка теми же mean/std, что были на обучении
    features_norm = (features - mean) / std

    x_tensor = torch.tensor(features_norm, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        logits = model(x_tensor)
        mode_hat = torch.argmax(logits, dim=1).item()

    return mode_hat

import matplotlib.pyplot as plt

def true_mode_schedule(k):
    if k < 100:
        return 0
    elif k < 200:
        return 1
    else:
        return 2


steps = 300

z = np.zeros(Acl1_new.shape[0])
z[:6] = np.array([1.0, 0.5, -0.5, 0.0, 0.0, 0.0])

z_history = []
y_history = []
u_history = []
true_modes = []
pred_modes = []
current_mode_for_control = 0
candidate_mode = None
candidate_count = 0
switch_confirm_steps = 20

# начальные значения для истории
u_history.extend([0.0, 0.0])
y_history.extend([
    (cbar @ z[:6].reshape(-1, 1)).item(),
    (cbar @ z[:6].reshape(-1, 1)).item()
])


for k in range(steps):
    true_mode = true_mode_schedule(k)

    y = (cbar @ z[:6].reshape(-1, 1)).item()
    y_history.append(y)

    # пока управление явно не восстанавливаем, ставим u=0 для истории
    # это упрощённый первый эксперимент
    u_history.append(0.0)

    if k >= 2:
        mode_hat = predict_mode(y_history, u_history, len(y_history) - 1)
    else:
        mode_hat = true_mode
    if mode_hat == current_mode_for_control:
        candidate_mode = None
        candidate_count = 0
    else:
        if candidate_mode == mode_hat:
            candidate_count += 1
        else:
            candidate_mode = mode_hat
            candidate_count = 1
        if candidate_count >= switch_confirm_steps:
            current_mode_for_control = candidate_mode
            candidate_mode = None
            candidate_count = 0

        

    Acl = select_closed_loop_matrix(current_mode_for_control)

    z = Acl @ z

    z_history.append(z.copy())
    true_modes.append(true_mode)
    pred_modes.append(mode_hat)

z_history = np.array(z_history)
y_plot = np.array(y_history[2:])

plt.figure()
plt.semilogy(np.linalg.norm(z_history, axis=1))
plt.title("Norm of closed-loop state")
plt.xlabel("k")
plt.ylabel("||z[k]||")
plt.grid(True)
plt.show()

plt.figure()
plt.plot(y_plot)
plt.title("Output y[k]")
plt.xlabel("k")
plt.ylabel("y[k]")
plt.grid(True)
plt.show()

