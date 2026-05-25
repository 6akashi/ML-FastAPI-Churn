# Определяем корень проекта относительно этого файла
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Папка для данных и моделей будет в корне проекта
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
DATA_DIR = os.path.join(BASE_DIR, "data")

# Путь к CSV с датасетом
DATASET_PATH = os.path.join(DATA_DIR, "churn_dataset.csv")

# Создаем папки, если их нет
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
