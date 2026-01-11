"""
Быстрый скрипт для проверки корректности создания .npy файлов.
"""
import numpy as np
from pathlib import Path

# Определяем корневую директорию проекта
project_root = Path(__file__).parent

# Определяем путь к директории с обработанными данными
processed_dir = project_root / "data" / "processed"

print("Проверка .npy файлов в директории:", processed_dir)

# Список файлов для проверки
files_to_check = [
    "X_train_scaled.npy",    # Масштабированные признаки обучающей выборки
    "X_test_scaled.npy",     # Масштабированные признаки тестовой выборки
    "y_train.npy",           # Целевые значения обучающей выборки
    "y_test.npy"            # Целевые значения тестовой выборки
]

# Проверяем каждый файл в списке
for file in files_to_check:
    file_path = processed_dir / file  # Полный путь к файлу
    
    if file_path.exists():
        # Загружаем данные из файла
        data = np.load(file_path)
        
        print(f"\n✓ {file}:")
        print(f"  Размерность: {data.shape}")
        print(f"  Тип данных: {data.dtype}")
        
        # Для одномерных массивов (y) показываем первые 3 значения
        # Для двумерных массивов (X) показываем первый образец
        if len(data.shape) == 1:
            print(f"  Первые 3 значения: {data[:3]}")
        else:
            print(f"  Первый образец: {data[0]}")
    else:
        print(f"\n❌ {file}: НЕ НАЙДЕН")
        print(f"  Проверьте, был ли выполнен Этап 2: Предварительная обработка данных")

# Дополнительная проверка согласованности данных
print("\n" + "="*50)
print("ДОПОЛНИТЕЛЬНЫЕ ПРОВЕРКИ:")
print("="*50)

# Проверяем количество образцов в обучающей и тестовой выборках
try:
    X_train = np.load(processed_dir / "X_train_scaled.npy")
    X_test = np.load(processed_dir / "X_test_scaled.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    
    # Проверка 1: Количество образцов в X и y должно совпадать
    if X_train.shape[0] == y_train.shape[0]:
        print("✓ Количество обучающих образцов в X_train и y_train совпадает")
    else:
        print(f"⚠ Несоответствие: X_train имеет {X_train.shape[0]} образцов, y_train имеет {y_train.shape[0]} образцов")
    
    if X_test.shape[0] == y_test.shape[0]:
        print("✓ Количество тестовых образцов в X_test и y_test совпадает")
    else:
        print(f"⚠ Несоответствие: X_test имеет {X_test.shape[0]} образцов, y_test имеет {y_test.shape[0]} образцов")
    
    # Проверка 2: Количество признаков должно быть одинаковым
    if X_train.shape[1] == X_test.shape[1]:
        print(f"✓ Количество признаков совпадает: {X_train.shape[1]}")
    else:
        print(f"⚠ Несоответствие признаков: X_train имеет {X_train.shape[1]}, X_test имеет {X_test.shape[1]}")
    
    # Проверка 3: Всего образцов должно быть 150 (для набора Iris)
    total_samples = X_train.shape[0] + X_test.shape[0]
    if total_samples == 150:
        print(f"✓ Общее количество образцов: {total_samples} (корректно для Iris)")
    else:
        print(f"⚠ Неожиданное количество образцов: {total_samples} (ожидалось 150)")
    
    # Проверка 4: Уникальные классы в y_train и y_test
    unique_train = np.unique(y_train)
    unique_test = np.unique(y_test)
    
    print(f"✓ Уникальные классы в y_train: {unique_train}")
    print(f"✓ Уникальные классы в y_test: {unique_test}")
    
    # Проверка 5: Масштабирование (среднее около 0, стандартное отклонение около 1)
    print(f"\nПроверка масштабирования обучающей выборки:")
    print(f"  Среднее (должно быть ~0): {X_train.mean(axis=0).round(4)}")
    print(f"  Стандартное отклонение (должно быть ~1): {X_train.std(axis=0).round(4)}")
    
except Exception as e:
    print(f"\n⚠ Ошибка при выполнении дополнительных проверок: {e}")

print("\n" + "="*50)
print("ПРОВЕРКА ЗАВЕРШЕНА")
print("="*50)