"""
main.py
=======
Entry point for the Wine Quality Predictor.

Run:
    python main.py
"""

from data_loader import load_data
from models import train_all, get_feature_importances
from evaluation import evaluate_all
from ui import build_app


def main():
    print("\nWine Quality Predictor — starting up\n")

    print("Loading and preprocessing data ...")
    data = load_data()
    for step, msg in data["pipeline_log"]:
        print(f"   [{step}] {msg}")

    print("\nTraining models ...")
    trained = train_all(
        data["X_train"],
        data["y_score_train"],
        data["y_bin_train"],
    )

    print("\nEvaluating on test set ...")
    metrics = evaluate_all(
        trained,
        data["X_test"],
        data["y_score_test"],
        data["y_bin_test"],
    )
    for name, m in metrics.items():
        print(f"   {name:22s}  Score F1={m['score_f1']:.4f}  "
              f"Binary AUC={m['bin_auc']:.4f}")

    print("\nComputing feature importances ...")
    importances = get_feature_importances(trained, data["feature_cols"])

    print("\nLaunching Gradio app ...")
    app = build_app(trained, data, metrics, importances)
    app.launch(share=False, inbrowser=True)


if __name__ == "__main__":
    main()
