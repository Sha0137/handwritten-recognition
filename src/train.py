import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import load_mnist
from model import CNN

def train_model(epochs=5, lr=0.001, batch_size=64):
    train_loader, test_loader = load_mnist(batch_size)

    model = CNN(num_classes=10)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        running_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader)}")

    torch.save(model.state_dict(), "saved_models/best_model.pth")
    print("Model saved!")

if __name__ == "__main__":
    train_model()
