from __future__ import annotations

from ml import load_housing_csv, save_artifact, train_artifact


def main() -> None:
    df = load_housing_csv()

    artifact = train_artifact(df, model_name="random_forest")
    save_artifact(artifact)

    print("Trained model:", artifact.model_name)
    print("RMSE:", artifact.metrics.rmse)
    print("R2:", artifact.metrics.r2)

    print("\nTop Important Features")
    if artifact.metrics.top_features:
        for item in artifact.metrics.top_features:
            print(f"{item['feature']}: {item['importance']:.6f}")
    else:
        print("(feature importance unavailable)")


if __name__ == "__main__":
    main()
