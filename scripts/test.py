import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
DATA_DIR = 'UECFOOD100'
MODEL_PATH = '/Users/sreemayibilla/Downloads/SRM/UROP/models/food_classifier_model.pth'
BATCH_SIZE = 32
TEST_SPLIT = 0.2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- DATASET CLASS ---
class FoodCategoryDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image, label

# --- MODEL CLASS ---
class FoodClassifier(nn.Module):
    def __init__(self, num_classes):
        super(FoodClassifier, self).__init__()
        self.resnet = models.resnet18(weights=None)  # weights=None since we'll load our own
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        return self.resnet(x)

# --- MAIN TEST FUNCTION ---
def main():
    # Image transforms
    data_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load dataset paths
    all_data = []
    class_map = {}
    class_id_counter = 0

    for category_folder in sorted(os.listdir(DATA_DIR)):
        category_path = os.path.join(DATA_DIR, category_folder)
        if os.path.isdir(category_path):
            if category_folder not in class_map:
                class_map[category_folder] = class_id_counter
                class_id_counter += 1
            label_id = class_map[category_folder]
            for image_file in os.listdir(category_path):
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(category_path, image_file)
                    all_data.append((img_path, label_id))

    num_classes = len(class_map)
    _, test_data = train_test_split(all_data, test_size=TEST_SPLIT, random_state=42)
    test_dataset = FoodCategoryDataset(test_data, transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Load model
    model = FoodClassifier(num_classes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # --- Evaluate on Test Set ---
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

    # --- Example single image prediction ---
    def predict_category(image_path):
        image = Image.open(image_path).convert('RGB')
        image_tensor = data_transforms(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = model(image_tensor)
            _, predicted_id = torch.max(output.data, 1)
        reverse_class_map = {v: k for k, v in class_map.items()}
        return reverse_class_map[predicted_id.item()]

    # Try prediction on one test image
    sample_image_path, true_label_id = test_data[0]
    predicted = predict_category(sample_image_path)
    true_label = {v: k for k, v in class_map.items()}[true_label_id]

    print("\n--- Sample Prediction ---")
    print(f"Image: {sample_image_path}")
    print(f"True Label: {true_label}")
    print(f"Predicted: {predicted}")

if __name__ == "__main__":
    main()
