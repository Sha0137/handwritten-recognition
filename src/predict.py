import argparse
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from model import CNN
from preprocess import preprocess_image_to_tensor
from utils import ensure_dir

def predict(image_path, checkpoint="saved_models/best_model.pth", num_classes=10, device=None, output_dir="predictions"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = CNN(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    img_tensor = preprocess_image_to_tensor(image_path)  # shape [1,1,H,W], float32
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy().squeeze()
        pred = int(probs.argmax())

    ensure_dir(output_dir)

    # Save a visualization with top-3 probabilities
    topk = min(3, len(probs))
    top_inds = probs.argsort()[::-1][:topk]
    top_vals = probs[top_inds]

    img = Image.open(image_path).convert("L")
    plt.figure(figsize=(4,4))
    plt.imshow(img, cmap="gray")
    plt.title(f"Pred: {pred}  Prob: {probs[pred]:.3f}")
    subtitle = "\n".join([f"{i}: {probs[i]:.3f}" for i in top_inds])
    plt.xlabel(subtitle)
    out_path = f"{output_dir}/pred_{os.path.basename(image_path)}"
    plt.axis("off")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    print(f"Predicted: {pred}")
    print("Top probabilities:")
    for i, v in zip(top_inds, top_vals):
        print(f"  {i}: {v:.4f}")
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--checkpoint", default="saved_models/best_model.pth")
    parser.add_argument("--num_classes", default=10, type=int)
    parser.add_argument("--output_dir", default="predictions")
    args = parser.parse_args()
    predict(args.image, checkpoint=args.checkpoint, num_classes=args.num_classes, output_dir=args.output_dir)
