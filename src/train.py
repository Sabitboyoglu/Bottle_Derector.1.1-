import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# Dataset sınıfı: Görsel + .txt içinden sınıf etiketleri okunacak
class BottleDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform

        # Klasördeki tüm görüntü dosyalarını sırala
        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.endswith('.png') or f.endswith('.jpg')
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        label_path = os.path.join(self.labels_dir, img_name.replace('.png', '.txt').replace('.jpg', '.txt'))

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Etiket dosyasından sınıf ID'lerini oku (burada ilk sınıfı alıyoruz)
        classes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        classes.append(int(parts[0]))

        # Şişe sayısını bulup sınıf olarak kullan (örnek: kaç şişe var)
        # Eğer sadece bir sınıf istiyorsan aşağıdaki gibi değiştirebilirsin
        if len(classes) == 0:
            label = torch.tensor(4)  # boş (bos) sınıfı
        else:
            # Burada örneğin, en çok tekrar eden sınıfı veya ilk sınıfı alabiliriz
            # Basitçe ilk sınıfı kullanalım:
            label = torch.tensor(classes[0])

        return image, label

def main():
    ROOT_DIR = "/Users/sabitboyoglu/Desktop/trex_digital_Ai/Bottle_Derector.1.1"
    IMG_DIR = os.path.join(ROOT_DIR, "splits/images")
    LABEL_DIR = os.path.join(ROOT_DIR, "splits/labels")

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    dataset = BottleDataset(IMG_DIR, LABEL_DIR, transform)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 5)  # 5 sınıf: sise, ters_sise, kapakli_sise, yatay_sise, bos

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    EPOCHS = 10

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(dataloader):.4f}")

    # Modeli kaydet
    os.makedirs(os.path.join(ROOT_DIR, "models"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ROOT_DIR, "models/bottle_model.pth"))
    print("Model başarıyla kaydedildi.")

if __name__ == "__main__":
    main()