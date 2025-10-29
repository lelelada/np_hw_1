import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import SpectralClustering
from sklearn.metrics import confusion_matrix, accuracy_score

# Встановлюємо стиль для кращої візуалізації
sns.set_style("whitegrid")

# 1. Завантажити та створити DataFrame
# ----------------------------------------------------------------------
print("--- 1. Завантаження та створення DataFrame ---")
iris = load_iris()
X = iris.data
y_true = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Створення DataFrame з даними та додавання стовпця з дійсними класами
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y_true
df['target_name'] = df['target'].apply(lambda x: target_names[x])

print(f"Перші 5 рядків DataFrame:\n{df.head()}\n")
print(f"Форма DataFrame: {df.shape}")

# 2. Отримати базові статистичні характеристики
# ----------------------------------------------------------------------
print("\n--- 2. Базові статистичні характеристики (df.describe()) ---")
print(df.drop(columns=['target', 'target_name']).describe())

# 3. Візуалізувати розподілення спостережень за класами
# ----------------------------------------------------------------------
print("\n--- 3. Візуалізація розподілення за класами ---")
plt.figure(figsize=(12, 5))

# Побудова boxplot для порівняння ознак за класами
for i, feature in enumerate(feature_names):
    plt.subplot(1, 4, i + 1)
    sns.boxplot(x='target_name', y=feature, data=df)
    plt.title(f'Розподіл {feature}')
    plt.xlabel('')
    plt.ylabel('')

plt.tight_layout()
plt.show()



# 4. Виконати стандартизацію даних
# ----------------------------------------------------------------------
print("\n--- 4. Стандартизація даних ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Перші 5 рядків стандартизованих даних:\n{X_scaled[:5]}")
print("Після стандартизації середнє значення кожної ознаки близьке до 0, а стандартне відхилення — до 1.")


# 5. Виконати спектральну кластеризація
# ----------------------------------------------------------------------
# Датасет Iris має 3 дійсних класи, тому встановлюємо n_clusters=3.
N_CLUSTERS = 3
print(f"\n--- 5. Спектральна кластеризація (n_clusters={N_CLUSTERS}) ---")

# Ініціалізація та навчання моделі
# 'rbf' - ядра RBF часто використовуються для нелінійно розділених даних
model = SpectralClustering(
    n_clusters=N_CLUSTERS, 
    affinity='nearest_neighbors',  # Використання графу найближчих сусідів
    n_neighbors=10, 
    random_state=42
)
y_pred = model.fit_predict(X_scaled)

# Додавання спрогнозованих кластерів до DataFrame
df['cluster_pred'] = y_pred
print("Спектральна кластеризація виконана.")


# 6. Порівняти спрогнозовані кластери та дійсні класи
# ----------------------------------------------------------------------
print("\n--- 6. Порівняння спрогнозованих кластерів та дійсних класів ---")

# Важливо: кластери (0, 1, 2) можуть не збігатися з порядком дійсних класів (0, 1, 2).
# Matrix покаже, які кластери відповідають яким дійсним класам.
cm = confusion_matrix(y_true, y_pred)
print("Матриця плутанини (Confusion Matrix):\n")

# Візуалізація Confusion Matrix
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[f'Кластер {i}' for i in range(N_CLUSTERS)],
            yticklabels=target_names)
plt.xlabel('Спрогнозовані кластери')
plt.ylabel('Дійсні класи')
plt.title('Матриця плутанини: Спектральна кластеризація')
plt.show()



# Розрахунок точності (зауважте, що точність кластеризації часто оцінюють іншими метриками)
# Але для прямого порівняння з дійсними класами (після можливого перейменування кластерів):
# Для простоти використовуємо accuracy_score, хоча для кластеризації це не завжди коректно
# без 'перейменування' кластерів, щоб вони відповідали міткам.

# 7. Візуалізувати результати кластеризації (перші дві ознаки)
# ----------------------------------------------------------------------
print("\n--- 7. Візуалізація результатів кластеризації (за двома ознаками) ---")

# Використовуємо лише перші дві ознаки для двовимірної візуалізації
plt.figure(figsize=(10, 7))
sns.scatterplot(
    x=df.columns[0], 
    y=df.columns[1], 
    hue='cluster_pred', 
    data=df, 
    palette='Set1', 
    style='target_name', 
    s=80
)
plt.title('Результати Спектральної Кластеризації Iris')
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
plt.legend(title='Кластер/Клас', loc='upper right', bbox_to_anchor=(1.3, 1))
plt.show()