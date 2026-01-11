# Iris Classification Project

## Описание
Полный ML pipeline для классификации видов ирисов...

## Структура проекта
- 01_data_ingestion/ - Загрузка данных
- 02_data_preprocessing/ - Предобработка
- 03_model_training/ - Обучение моделей
- 04_model_evaluation/ - Оценка
- 05_model_serving/ - Развертывание

## Как использовать
1. Установите зависимости: `pip install -r requirements.txt`
2. Запустите все стадии: `python run_all.py`
3. Используйте модель: `python predict_new.py --features 5.1 3.5 1.4 0.2`