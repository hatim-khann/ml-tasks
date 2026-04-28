from __future__ import annotations

from ml import load_iris_csv, save_artifact, train_artifact


def main() -> None:
    df = load_iris_csv()
    artifact = train_artifact(df)
    save_artifact(artifact)

    print("Trained model:", artifact.model_name)
    print("Accuracy:", artifact.metrics.accuracy)
    print("Labels:", artifact.metrics.labels)
    print("Confusion Matrix:")
    for row in artifact.metrics.confusion_matrix:
        print(row)


if __name__ == "__main__":
    main()
