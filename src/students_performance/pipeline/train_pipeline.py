from students_performance.components.data_ingestion import DataIngestion
from students_performance.components.data_preprocessing import DataPreprocessing
from students_performance.components.model_trainer import ModelTrainer
from students_performance.components.model_evaluation import ModelEvaluation


def main():
    DataIngestion().download_data()
    DataPreprocessing().initiate_preprocessing()
    ModelTrainer().train()
    ModelEvaluation().evaluate()


if __name__ == "__main__":
    main()
