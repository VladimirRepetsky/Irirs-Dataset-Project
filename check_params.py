from sklearn.linear_model import LogisticRegression
import inspect

# Получаем все корректные параметры для LogisticRegression
params = inspect.signature(LogisticRegression.__init__).parameters
print("Корректные параметры для LogisticRegression:")
for param in params:
    print(f"  - {param}")

# Тестируем, какие параметры работают
print("\nТестирование комбинаций параметров:")

# Тест 1: По умолчанию
print("\n1. Параметры по умолчанию:")
try:
    lr1 = LogisticRegression()
    print("   ✓ Работает с параметрами по умолчанию")
except Exception as e:
    print(f"   ✗ Ошибка: {e}")

# Тест 2: С multi_class
print("\n2. С multi_class='auto':")
try:
    lr2 = LogisticRegression(multi_class='auto')
    print("   ✓ Работает с multi_class='auto'")
except Exception as e:
    print(f"   ✗ Ошибка: {e}")

# Тест 3: Ваши текущие параметры
print("\n3. С вашими текущими параметрами:")
try:
    lr3 = LogisticRegression(
        C=1.0,
        max_iter=100,
        random_state=42,
        solver='lbfgs',
        multi_class='auto'
    )
    print("   ✓ Работает со всеми вашими параметрами")
except Exception as e:
    print(f"   ✗ Ошибка: {e}")

# Тест 4: Без multi_class
print("\n4. Без multi_class:")
try:
    lr4 = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    print("   ✓ Работает без multi_class")
except Exception as e:
    print(f"   ✗ Ошибка: {e}")

# Тест 5: Проверка версии scikit-learn
print("\n5. Информация о версии scikit-learn:")
import sklearn
print(f"   Версия scikit-learn: {sklearn.__version__}")

# Проверка совместимости multi_class с разными версиями
print("\n6. Проверка совместимости multi_class:")
print("   multi_class='auto' доступен начиная с версии 0.22")

# Тест фактического создания модели с обучением
print("\n7. Тест создания и обучения модели:")
import numpy as np

# Создаем простые тестовые данные
X_test = np.random.rand(10, 4)
y_test = np.random.randint(0, 3, 10)

try:
    lr_final = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    lr_final.fit(X_test, y_test)
    print("   ✓ Модель успешно создана и обучена")
    
    # Проверяем параметры обученной модели
    print(f"   Параметры обученной модели: {lr_final.get_params()}")
    
except Exception as e:
    print(f"   ✗ Ошибка при обучении: {e}")