from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import torch
import torch.optim as optim

def train_yawn_model(dataset_path="dataset", epochs=10, batch_size=16, save_path="models/yawn_model.pth"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    try:
        dataset = datasets.ImageFolder(dataset_path, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    except Exception as e:
        print(f"Error loading dataset: {e}. Make sure '{dataset_path}' exists and has class folders.")
        return

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    
    # Load previously poor/existing model if it exists to fine-tune it
    import os
    if os.path.exists(save_path):
        print(f"Loading existing model from {save_path} to fine-tune...")
        try:
            model.load_state_dict(torch.load(save_path, map_location=device))
        except Exception as e:
            print(f"Failed to load weights: {e}. Starting fresh.")
            
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_yawn_model()
