import os
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_loader import load_mnist
from model import CNN
from utils import ensure_dir  # small helper in utils.py to create folder

def evaluate(checkpoint_path="saved_models/best_model.pth", batch_size=128, num_classes=10, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    _, test_loader = load_mnist(batch_size=batch_size)

    model = CNN(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc:.4f}\n")

    print("Classification Report:")
    print(classification_report(all_labels, all_preds, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    save_dir = "experiments/eval"
    ensure_dir(save_dir)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    # Save raw results
    np.savez(os.path.join(save_dir, "results.npz"),
             preds=all_preds, labels=all_labels, accuracy=acc)
    print("Saved raw predictions and labels.")

if __name__ == "__main__":
    evaluate()
