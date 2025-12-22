import os
from pathlib import Path

# Root is current directory (DO NOT create project root)
ROOT_DIR = Path.cwd()

# List of directories to create
DIRECTORIES = [
    "src/students_performance/components",
    "src/students_performance/pipeline",
    "src/students_performance/utils",
    "config",
    "data/raw",
    "data/processed",
    "artifacts/models",
    "artifacts/reports",
    "notebooks",
    "logs",
    "tests"
]

# List of files to create
FILES = [
    "src/students_performance/__init__.py",

    "src/students_performance/components/__init__.py",
    "src/students_performance/components/data_ingestion.py",
    "src/students_performance/components/data_preprocessing.py",
    "src/students_performance/components/feature_engineering.py",
    "src/students_performance/components/model_trainer.py",
    "src/students_performance/components/model_evaluation.py",

    "src/students_performance/pipeline/__init__.py",
    "src/students_performance/pipeline/train_pipeline.py",
    "src/students_performance/pipeline/predict_pipeline.py",

    "src/students_performance/utils/__init__.py",
    "src/students_performance/utils/common.py",
    "src/students_performance/utils/logger.py",

    "src/students_performance/exception.py",

    "config/config.yaml",

    "tests/__init__.py",
    "tests/test_data_pipeline.py",

    "README.md",
    "requirements.txt",
    "setup.py",
    ".gitignore"
]


def create_directories():
    for dir_path in DIRECTORIES:
        full_path = ROOT_DIR / dir_path
        full_path.mkdir(parents=True, exist_ok=True)


def create_files():
    for file_path in FILES:
        full_path = ROOT_DIR / file_path
        if not full_path.exists():
            full_path.touch()


if __name__ == "__main__":
    create_directories()
    create_files()
    print("✅ Project structure created successfully!")
