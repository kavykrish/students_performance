from students_performance.components.data_ingestion import DataIngestion

def main():
    ingestion = DataIngestion()
    ingestion.download_data()
    data_path = ingestion.get_data_path()
    print(f"Data stored at: {data_path}")

if __name__ == "__main__":
    main()
