from collections import Counter
from models.mlp import MLP
from data.ndist import load_nist_splits


if __name__ == "__main__":
    # Dataset loading
    (X, y), validation, (X_test, y_test) = load_nist_splits(max_samples_per_class=500)
    print(f"Train: {X.shape[0]} | Validation: {validation[0].shape[0]} | Test: {X_test.shape[0]}")

    counts = Counter(y.argmax(axis=1).data.tolist())

    for classe, count in sorted(counts.items()):
        print(f"Training label {classe}: {count} images")

    print("X min:", X.min().item())
    print("X max:", X.max().item())
    print("X mean:", X.mean().item())
    print("X dtype:", X.data.dtype)

    input_size = X.shape[1]
    hidden_sizes = [128, 64]
    output_size = y.shape[1]

    # Creates MLP instance
    mlp = MLP(input_size=input_size, hidden_size=hidden_sizes, output_size=output_size)

    # MLP training
    print("\nStarting MLP training")
    mlp.train(X, y, epochs=1000, lr=0.05, validation_data=validation)

    # Evaluate the held-out test set once after training
    preds = mlp.inference(X_test)
    labels = y_test.argmax(axis=1)
    accuracy = preds.equal(labels).mean().item()
    print(f"Test Accuracy: {accuracy:.2%}")
