import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from pathlib import Path
from typing import Tuple
import random, json
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os

torch.manual_seed(0)
BATCH_SIZE = 4096
MAX_EPOCHS = 30


class ImgDataset(Dataset):
    def __init__(self, data_dir, classes, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.classes = classes
        self.label_to_num = {c: i for i, c in enumerate(classes)}

        self.samples = []
        for file in sorted(self.data_dir.glob("*.png")):
            label = self.label_creator(file.stem)
            self.samples.append((file, self.label_to_num[label]))
        
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
            
        return img, label, path.name
    
    def label_creator(self, name):
        return name.split("_", 1)[0]


class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.pool0 = nn.MaxPool2d(4, 4)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1)
        self.conv5 = nn.Conv2d(256, 128, kernel_size=3, padding=1, stride=1)
        self.conv6 = nn.Conv2d(128, 64, kernel_size=3, padding=1, stride=1)

        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.2)
        self.dropout4 = nn.Dropout(0.2)
        self.dropout5 = nn.Dropout(0.2)
        self.dropout6 = nn.Dropout(0.5)

        self.norm1 = nn.BatchNorm2d(32)
        self.norm2 = nn.BatchNorm2d(64)
        self.norm3 = nn.BatchNorm2d(128)
        self.norm4 = nn.BatchNorm2d(256)
        self.norm5 = nn.BatchNorm2d(128)
        self.norm6 = nn.BatchNorm2d(64)

        self.fc2 = nn.Linear(576, 9)

    def forward(self, x):
        x = self.pool0(x)
        
        x = self.conv1(x)
        x = self.dropout1(x)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.pool(x)
        
        x = self.conv2(x)
        x = self.dropout2(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        x = self.conv3(x)
        x = self.dropout3(x)
        x = self.norm3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        x = self.conv4(x)
        x = self.dropout4(x)
        x = self.norm4(x)
        x = F.relu(x)
        x = self.pool(x)
        
        x = self.conv5(x)
        x = self.dropout5(x)
        x = self.norm5(x)
        x = F.relu(x)
        
        x = self.conv6(x)
        x = self.dropout6(x)
        x = self.norm6(x)
        x = F.relu(x)
        
        x = torch.flatten(x, 1)
        x = self.fc2(x)
        return x


def test(model, classes, device, test_loader):
    model.eval()
    
    test_loss = 0
    correct = 0
    seen = 0
    with torch.inference_mode():
        for img, target, filename in test_loader:
            img = img.to(device)
            target = target.to(device)
            
            output = model(img)
            test_loss += nn.CrossEntropyLoss()(output, target).item()
            
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            seen += img.size(0)

            for name, prd in zip(filename, pred.cpu().tolist()):
                print(f"{name}: {classes[prd[0]]}")

    test_loss /= len(test_loader)
    test_accuracy = 100 * correct / seen
    print(f"Test Loss: {test_loss:.6f}, Test Accuracy: {test_accuracy:.2f}%")

    return test_loss, test_accuracy


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    data_dir = Path("output")
    classes = ['Circle', 'Heptagon', 'Hexagon', 'Nonagon', 'Octagon',
               'Pentagon', 'Square', 'Star', 'Triangle']
    
    mean = torch.tensor([0.4971, 0.4980, 0.4983])
    var = torch.tensor([0.1025, 0.1030, 0.1020])
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean.tolist(), var.tolist())
        ])

    test_dataset = ImgDataset(data_dir=data_dir, classes=classes, transform=transform)
    test_loader = DataLoader(test_dataset, shuffle=False)
    
    model_path = "CNN.ZZZ"
    state = torch.load(model_path, map_location=device)
    model = ConvNet().to(device)
    model.load_state_dict(state)

    test_loss, test_accuracy = test(model=model, classes=classes, device=device, test_loader=test_loader)
    print(f"Final Test Loss: {test_loss:.4f}, Final Test Accuracy: {test_accuracy:.2f}%")