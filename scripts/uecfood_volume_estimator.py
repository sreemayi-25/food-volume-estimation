import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# --- 1. CONFIGURATION ---
# The path to your dataset folder. This script now assumes the following structure:
# UROP/
# ├── UECFOOD100/
# │   ├── 1/  (e.g., Rice)
# │   │   ├── 1.jpg
# │   │   ├── ...
# │   ├── 2/  (e.g., Eel on rice)
# │   │   ├── ...
# │   └── ...
# └── food_classifier.py
DATA_DIR = 'UECFOOD100'

# Hyperparameters
NUM_EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
TEST_SPLIT = 0.2

# Check for GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- 2. CUSTOM DATASET CLASS ---
class FoodCategoryDataset(Dataset):
    """
    A custom PyTorch Dataset for food image classification.

    This class handles loading images and their corresponding category labels,
    which are inferred from the subdirectory names.
    """
    def __init__(self, data_list, transform=None):
        """
        Initializes the dataset.
        Args:
            data_list (list): A list of tuples, where each tuple is (image_path, label_id).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        """Returns the total number of samples."""
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        Retrieves a single sample (image and label) by its index.
        Args:
            idx (int): Index of the sample to retrieve.
        """
        img_path, label = self.data_list[idx]
        
        # Load the image
        image = Image.open(img_path).convert('RGB')

        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)
        
        # Convert label to a tensor
        label = torch.tensor(label, dtype=torch.long)

        return image, label

# --- 3. MODEL ARCHITECTURE ---
class FoodClassifier(nn.Module):
    """
    A neural network for food category classification using a pre-trained ResNet.

    This model uses a pre-trained ResNet-18 as a feature extractor. We replace
    the final fully connected layer with a new one for our classification task.
    """
    def __init__(self, num_classes):
        super(FoodClassifier, self).__init__()
        # Load a pre-trained ResNet-18 model
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Freeze all the parameters of the pre-trained model
        for param in self.resnet.parameters():
            param.requires_grad = False
            
        # Replace the final fully connected layer with a new one for classification
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes) # Output a probability for each class
        )
        
    def forward(self, x):
        return self.resnet(x)

# --- 4. PREPARATION AND TRAINING ---
def main():
    """
    Main function to set up the data, model, and run the training loop.
    """
    # Define image transformations for the model
    data_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Build the list of image paths and their corresponding labels
    all_data = []
    class_map = {}
    class_id_counter = 0

    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory '{DATA_DIR}' not found.")
        print("Please ensure your dataset is located at that path.")
        return

    for category_folder in sorted(os.listdir(DATA_DIR)):
        category_path = os.path.join(DATA_DIR, category_folder)
        if os.path.isdir(category_path):
            # The folder name is our category label
            if category_folder not in class_map:
                class_map[category_folder] = class_id_counter
                class_id_counter += 1
            
            label_id = class_map[category_folder]
            
            for image_file in os.listdir(category_path):
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(category_path, image_file)
                    all_data.append((img_path, label_id))

    if not all_data:
        print("Error: No images found in the dataset directory.")
        return

    num_classes = len(class_map)
    print(f"Found {len(all_data)} images belonging to {num_classes} categories.")
    
    # Split the data into training and testing sets
    train_data, test_data = train_test_split(all_data, test_size=TEST_SPLIT, random_state=42)

    # Create the dataset and data loader
    train_dataset = FoodCategoryDataset(train_data, transform=data_transforms)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    test_dataset = FoodCategoryDataset(test_data, transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize the model, loss function, and optimizer
    model = FoodClassifier(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss() # Use Cross-Entropy for classification
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    print("Starting training...")
    model.train() # Set the model to training mode
    
    for epoch in range(NUM_EPOCHS):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Loss: {running_loss / len(train_loader):.4f}")

    print("Finished Training!")
    
    # Save the trained model
    model_save_path = 'food_classifier_model.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

    # --- 5. INFERENCE AND EVALUATION ---
    def evaluate_model(model, dataloader):
        """
        Evaluates the model on a given dataset.
        """
        model.eval() # Set the model to evaluation mode
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy

    train_accuracy = evaluate_model(model, train_loader)
    test_accuracy = evaluate_model(model, test_loader)
    
    print(f"\nTraining Accuracy: {train_accuracy:.2f}%")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    
    # Example prediction on a single image
    def predict_category(model, image_path, class_map):
        """
        Predicts the category of a single food item from an image.
        """
        model.eval()
        transform = data_transforms
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            output = model(image_tensor)
            _, predicted_id = torch.max(output.data, 1)
            
        reverse_class_map = {v: k for k, v in class_map.items()}
        predicted_category = reverse_class_map[predicted_id.item()]
        
        return predicted_category
    
    if train_data:
        sample_image_path, true_label_id = train_data[0]
        predicted_category = predict_category(model, sample_image_path, class_map)
        true_category = {v: k for k, v in class_map.items()}[true_label_id]
        
        print("\n--- Sample Prediction ---")
        print(f"Image path: {sample_image_path}")
        print(f"True Category: {true_category}")
        print(f"Predicted Category: {predicted_category}")

if __name__ == "__main__":
    main()
