"""
Проверка корректности создания всех бинарных файлов.
"""
import numpy as np
import joblib
from pathlib import Path

print("="*60)
print("ПРОВЕРКА БИНАРНЫХ ФАЙЛОВ")
print("="*60)

# Определяем корневую директорию проекта
project_root = Path(__file__).parent

# 1. Проверка .npy файлов
print("\n1. ПРОВЕРКА .NPY ФАЙЛОВ (массивы NumPy)")
print("-"*40)

processed_dir = project_root / "data" / "processed"
npy_files = {
    "X_train_scaled.npy": "Признаки обучающей выборки (масштабированные)",
    "X_test_scaled.npy": "Признаки тестовой выборки (масштабированные)",
    "y_train.npy": "Метки обучающей выборки",
    "y_test.npy": "Метки тестовой выборки"
}

for file, description in npy_files.items():
    file_path = processed_dir / file
    if file_path.exists():
        # Загружаем данные
        data = np.load(file_path)
        print(f"✓ {file}: {description}")
        print(f"  Размерность: {data.shape}")
        print(f"  Тип данных: {data.dtype}")
        
        # Для числовых данных показываем статистику
        if np.issubdtype(data.dtype, np.number):
            print(f"  Минимум: {data.min():.3f}, Максимум: {data.max():.3f}, Среднее: {data.mean():.3f}")
        else:
            print(f"  Тип: нечисловые данные")
        
        # Показываем пример данных
        if len(data.shape) == 1:  # Одномерный массив (метки)
            print(f"  Пример значений: {data[:5]}")
            # Для меток показываем уникальные значения
            unique_values = np.unique(data)
            print(f"  Уникальные значения: {unique_values}")
            print(f"  Количество уникальных: {len(unique_values)}")
        else:  # Двумерный массив (признаки)
            print(f"  Первый образец: {data[0].round(3)}")
            # Для признаков показываем статистику по столбцам
            if data.shape[0] > 0:
                print(f"  Количество признаков: {data.shape[1]}")
                
    else:
        print(f"❌ {file}: ОТСУТСТВУЕТ")
    print()  # Пустая строка для разделения

# 2. Проверка .joblib файлов
print("\n2. ПРОВЕРКА .JOBLIB ФАЙЛОВ (объекты Python)")
print("-"*40)

models_dir = project_root / "data" / "models"
joblib_files = {
    "standard_scaler.joblib": "Объект StandardScaler"
}

for file, description in joblib_files.items():
    file_path = models_dir / file
    if file_path.exists():
        # Загружаем объект
        obj = joblib.load(file_path)
        print(f"✓ {file}: {description}")
        print(f"  Тип объекта: {type(obj).__name__}")
        
        # Специальная обработка для StandardScaler
        if hasattr(obj, 'mean_'):
            print(f"  Выученные средние значения: {obj.mean_.round(3)}")
            print(f"  Выученные стандартные отклонения: {obj.scale_.round(3)}")
            print(f"  Количество масштабированных признаков: {len(obj.mean_)}")
            
            # Проверяем, соответствует ли количество признаков данным
            if 'X_train_scaled.npy' in npy_files:
                X_train_path = processed_dir / "X_train_scaled.npy"
                if X_train_path.exists():
                    X_train = np.load(X_train_path)
                    if len(obj.mean_) == X_train.shape[1]:
                        print(f"  ✓ Количество признаков соответствует данным")
                    else:
                        print(f"  ⚠ Несоответствие: масштабатор для {len(obj.mean_)} признаков, данные имеют {X_train.shape[1]}")
        
        # Проверяем другие важные атрибуты
        print(f"  Основные атрибуты:")
        attributes = [attr for attr in dir(obj) if not attr.startswith('_')]
        
        # Группируем атрибуты по типам
        methods = []
        properties = []
        other_attrs = []
        
        for attr in attributes[:15]:  # Ограничиваем для читаемости
            attr_value = getattr(obj, attr)
            if callable(attr_value):
                methods.append(attr)
            elif not callable(attr_value):
                properties.append(attr)
            else:
                other_attrs.append(attr)
        
        if properties:
            print(f"    Свойства: {', '.join(properties[:5])}{'...' if len(properties) > 5 else ''}")
        if methods:
            print(f"    Методы: {', '.join(methods[:5])}{'...' if len(methods) > 5 else ''}")
            
        # Размер файла
        file_size = file_path.stat().st_size
        print(f"  Размер файла: {file_size:,} байт ({file_size/1024:.2f} KB)")
        
    else:
        print(f"❌ {file}: ОТСУТСТВУЕТ")
    print()  # Пустая строка для разделения

# 3. Дополнительные проверки целостности
print("\n3. ДОПОЛНИТЕЛЬНЫЕ ПРОВЕРКИ ЦЕЛОСТНОСТИ")
print("-"*40)

# Проверяем согласованность всех данных
all_npy_exist = all((processed_dir / file).exists() for file in npy_files.keys())

if all_npy_exist:
    print("✓ Все .npy файлы присутствуют")
    
    # Загружаем все данные для проверки
    X_train = np.load(processed_dir / "X_train_scaled.npy")
    X_test = np.load(processed_dir / "X_test_scaled.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    
    # Проверка 1: Соответствие размеров
    print("\nПроверка соответствия размеров:")
    
    if X_train.shape[0] == y_train.shape[0]:
        print(f"  ✓ X_train и y_train: {X_train.shape[0]} образцов")
    else:
        print(f"  ⚠ Несоответствие: X_train {X_train.shape[0]} образцов, y_train {y_train.shape[0]} образцов")
    
    if X_test.shape[0] == y_test.shape[0]:
        print(f"  ✓ X_test и y_test: {X_test.shape[0]} образцов")
    else:
        print(f"  ⚠ Несоответствие: X_test {X_test.shape[0]} образцов, y_test {y_test.shape[0]} образцов")
    
    # Проверка 2: Одинаковое количество признаков
    if X_train.shape[1] == X_test.shape[1]:
        print(f"  ✓ Одинаковое количество признаков: {X_train.shape[1]}")
    else:
        print(f"  ⚠ Разное количество признаков: train={X_train.shape[1]}, test={X_test.shape[1]}")
    
    # Проверка 3: Общее количество образцов (для Iris должно быть 150)
    total_samples = X_train.shape[0] + X_test.shape[0]
    print(f"  Общее количество образцов: {total_samples}")
    if total_samples == 150:
        print(f"  ✓ Корректно для набора данных Iris")
    
    # Проверка 4: Уникальные метки
    print("\nПроверка меток:")
    print(f"  Уникальные метки в y_train: {np.unique(y_train)}")
    print(f"  Уникальные метки в y_test: {np.unique(y_test)}")
    
    # Проверка 5: Статистика масштабирования
    print("\nПроверка масштабирования:")
    print(f"  X_train - Среднее: {X_train.mean(axis=0).round(3)}")
    print(f"  X_train - Стандартное отклонение: {X_train.std(axis=0).round(3)}")
    
    # X_test не обязательно имеет среднее 0 и std 1
    print(f"  X_test - Среднее: {X_test.mean(axis=0).round(3)}")
    print(f"  X_test - Стандартное отклонение: {X_test.std(axis=0).round(3)}")
    
else:
    print("⚠ Не все .npy файлы присутствуют, пропускаем дополнительные проверки")

print("\n" + "="*60)
print("ПРОВЕРКА ЗАВЕРШЕНА")
print("="*60)

# Краткая сводка
print("\n📊 КРАТКАЯ СВОДКА:")
print("-"*40)

# Подсчитываем существующие файлы
npy_count = sum(1 for file in npy_files.keys() if (processed_dir / file).exists())
joblib_count = sum(1 for file in joblib_files.keys() if (models_dir / file).exists())

print(f"Найдено .npy файлов: {npy_count}/{len(npy_files)}")
print(f"Найдено .joblib файлов: {joblib_count}/{len(joblib_files)}")

if npy_count == len(npy_files) and joblib_count == len(joblib_files):
    print("\n✅ ВСЕ ФАЙЛЫ СОЗДАНЫ КОРРЕКТНО!")
    print("   Данные готовы для обучения моделей.")
else:
    print(f"\n⚠ Отсутствуют файлы:")
    for file in npy_files.keys():
        if not (processed_dir / file).exists():
            print(f"   - {file}")
    for file in joblib_files.keys():
        if not (models_dir / file).exists():
            print(f"   - {file}")
    print("\n   Пожалуйста, выполните Этап 2: Предварительная обработка данных.")

# Инструкция по загрузке данных
print("\n💡 ИНСТРУКЦИЯ ПО ЗАГРУЗКЕ ДАННЫХ:")
print("-"*40)
print("Для загрузки в Python используйте:")
print("""
# Для признаков и меток:
import numpy as np
X_train = np.load('data/processed/X_train_scaled.npy')
y_train = np.load('data/processed/y_train.npy')

# Для масштабатора:
import joblib
scaler = joblib.load('data/models/standard_scaler.joblib')
""")