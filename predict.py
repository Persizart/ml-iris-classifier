from pathlib import Path
import argparse
import joblib


MODEL_PATH = Path("model.joblib")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classifica uma flor Iris usando um modelo treinado."
    )
    parser.add_argument("--sepal-length", type=float, required=True)
    parser.add_argument("--sepal-width", type=float, required=True)
    parser.add_argument("--petal-length", type=float, required=True)
    parser.add_argument("--petal-width", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model.joblib não encontrado. Rode primeiro: python train.py"
        )

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    target_names = artifact["target_names"]

    sample = [[
        args.sepal_length,
        args.sepal_width,
        args.petal_length,
        args.petal_width,
    ]]

    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]

    print(f"Classe prevista: {target_names[prediction]}")
    print("\nProbabilidades:")

    for name, probability in zip(target_names, probabilities):
        print(f"- {name}: {probability:.2%}")


if __name__ == "__main__":
    main()
