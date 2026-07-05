import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import random
from sklearn.model_selection import GroupShuffleSplit

# Фиксация случайных seed'ов
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

from dataset3 import build_dataset
from nn_model3 import ModeClassifier

# 1. Генерация датасета
print("Генерация датасета...")
X, y, groups = build_dataset(steps_per_mode=400, trajectories_per_mode=200)
print("Форма X:", X.shape)
print("Форма y:", y.shape)
print("Распределение классов:", np.bincount(y))

# # 2. Разделение на train/test
# num_samples = X.shape[0]
# indices = np.arange(num_samples)
# np.random.shuffle(indices)

# train_size = int(0.8 * num_samples)
# train_idx = indices[:train_size]
# test_idx = indices[train_size:]

# Замени random split на GroupShuffleSplit
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X[train_idx]
y_train = y[train_idx]
X_test = X[test_idx]
y_test = y[test_idx]

print("\nTrain size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

# # 3. НОРМИРОВКА НЕ НУЖНА – признаки уже относительные!
# # Оставляем как есть, либо используем RobustScaler, но проще без.
# print("\nНормировка отключена (признаки уже относительны).") 

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std < 1e-8] = 1.0

np.save("mean.npy", mean)
np.save("std.npy", std)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

print("Нормировка включена.") 

# 4. Тензоры и DataLoader
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# 5. Взвешенный лосс для борьбы с дисбалансом классов
class_counts = np.bincount(y_train)
weights = 1.0 / class_counts
# Нормировка, чтобы веса не меняли общий масштаб лосса
norm_weights = weights / weights.sum() * len(class_counts)
class_weights = torch.tensor(norm_weights, dtype=torch.float32)
print("Веса классов:", class_weights)

criterion = nn.CrossEntropyLoss(weight=class_weights)


# 6. Модель и оптимизатор
model = ModeClassifier(input_size=14, hidden_size=128, output_size=3)
print("\nМодель создана:")
print(model)

optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
# Используем косинусный отжиг вместо ReduceLROnPlateau (часто стабильнее)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)

# 7. Обучение
print("\nНачало обучения...")
num_epochs = 300
best_test_acc = 0.0
patience_counter = 0
early_stop_patience = 50

for epoch in range(num_epochs):
    # Обучение
    model.train()
    train_loss = 0.0
    for batch_X, batch_y in train_loader:
        # Аугментация: добавление небольшого гауссова шума ко входу
        # noise = torch.randn_like(batch_X) * 0.02
        # batch_X_aug = batch_X + noise
        
        # outputs = model(batch_X_aug)
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    scheduler.step()
    
    # Подсчёт точности
    model.eval()
    with torch.no_grad():
        train_outputs = model(X_train_tensor)
        _, train_predicted = torch.max(train_outputs, 1)
        train_accuracy = (train_predicted == y_train_tensor).sum().item() / y_train_tensor.size(0)
        
        test_outputs = model(X_test_tensor)
        _, test_predicted = torch.max(test_outputs, 1)
        test_accuracy = (test_predicted == y_test_tensor).sum().item() / y_test_tensor.size(0)
    
    # Сохранение лучшей модели и early stopping
    if test_accuracy > best_test_acc:
        best_test_acc = test_accuracy
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], "
              f"Loss: {train_loss:.6f}, "
              f"Train Acc: {train_accuracy:.4f}, "
              f"Test Acc: {test_accuracy:.4f}")
    
    if patience_counter >= early_stop_patience:
        print(f"\nEarly stopping at epoch {epoch+1}")
        break

# 8. Финальная оценка
print("\n" + "="*50)
print("Обучение завершено!")
print(f"Лучшая точность на тесте: {best_test_acc:.4f}")

model.load_state_dict(torch.load('best_model.pth'))
model.eval()

with torch.no_grad():
    final_train_outputs = model(X_train_tensor)
    _, final_train_predicted = torch.max(final_train_outputs, 1)
    final_train_accuracy = (final_train_predicted == y_train_tensor).sum().item() / y_train_tensor.size(0)
    
    final_test_outputs = model(X_test_tensor)
    _, final_test_predicted = torch.max(final_test_outputs, 1)
    final_test_accuracy = (final_test_predicted == y_test_tensor).sum().item() / y_test_tensor.size(0)

print(f"Финальная Train accuracy: {final_train_accuracy:.4f}")
print(f"Финальная Test accuracy:  {final_test_accuracy:.4f}")

from sklearn.metrics import confusion_matrix, classification_report
print("\nConfusion matrix:")
print(confusion_matrix(y_test, final_test_predicted.numpy()))
print("\nClassification report:")
print(classification_report(y_test, final_test_predicted.numpy(), target_names=['Mode 0', 'Mode 1', 'Mode 2']))
torch.save(model.state_dict(), "mode_classifier.pth") 