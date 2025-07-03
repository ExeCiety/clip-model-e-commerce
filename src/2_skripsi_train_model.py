"""
2_skripsi_train_model.py
"""

# Install library yang dibutuhkan (hanya perlu di Google Colab)
!pip install open_clip_torch pandas tqdm

# Mount Google Drive agar bisa mengakses data di Drive (hanya di Colab)
from google.colab import drive
drive.mount('/content/drive')

# Import library yang akan digunakan
import pandas as pd
from PIL import Image
import requests
from io import BytesIO
from torch.utils.data import Dataset
import time

# Path ke project di Google Drive
project_path = '/content/drive/MyDrive/Kuliah/Skripsi/Project'

# Membuat custom Dataset untuk produk (image + caption)
class ProductDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        # Membaca file CSV yang berisi data gambar dan caption
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        # Mengembalikan jumlah data pada dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Mengambil URL gambar dan caption berdasarkan index
        image_url = self.data.iloc[idx]['image_url']
        caption = self.data.iloc[idx]['caption']

        # Looping untuk mengatasi error download image, misal timeout
        while True:
            try:
                # Mengambil gambar dari URL dengan batas waktu 10 detik
                response = requests.get(image_url, timeout=10)
                # Mengecek apakah request berhasil
                response.raise_for_status()

                # Jika berhasil, konversi ke RGB dan lakukan transformasi jika ada
                image = Image.open(BytesIO(response.content)).convert('RGB')
                if self.transform:
                    image = self.transform(image)

                return image, caption

            except requests.exceptions.HTTPError as e:
                # Jika file tidak ditemukan/terlarang, return None
                if e.response.status_code in [403, 404]:
                    return None, None

            except requests.exceptions.RequestException as e:
                # Jika ada error lain, tunggu sebentar lalu coba lagi
                print(f"Request error: {e}")
                time.sleep(2) # Jeda 2 detik sebelum retry

from torch.utils.data import DataLoader
import open_clip
import torch

# Inisialisasi model CLIP dan tokenizer dari open_clip
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16-SigLIP2-512', pretrained='webli')
tokenizer = open_clip.get_tokenizer('ViT-B-16-SigLIP2-512')

# Pindahkan model ke GPU jika tersedia
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Fungsi untuk skip data yang gagal di-load (misal gambar gagal didownload)
def collate_fn_skip_none(batch):
    # Filter batch, hanya ambil yang image-nya tidak None
    batch = [item for item in batch if item[0] is not None]

    # Jika batch kosong, return tensor kosong
    if not batch:
        return torch.tensor([]), []

    # Jika batch ada isinya, gunakan collate default
    return torch.utils.data.default_collate(batch)

# Membuat dataset dan dataloader
dataset = ProductDataset(csv_file=f'{project_path}/dataset/products.csv', transform=preprocess)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=12, collate_fn=collate_fn_skip_none)

import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time

# Inisialisasi optimizer dan loss function
optimizer = optim.AdamW(model.parameters(), lr=5e-6)
loss_img = nn.CrossEntropyLoss()
loss_txt = nn.CrossEntropyLoss()

# Mulai training
for epoch in range(10):  # Bisa diganti sesuai kebutuhan
    model.train()
    total_loss = 0.0

    for images, captions in tqdm(dataloader):
        # Skip jika batch kosong (semua image gagal)
        if images.nelement() == 0:
          continue

        images = images.to(device)

        # Tokenisasi caption menjadi input untuk model
        text_tokens = tokenizer(captions).to(device)

        optimizer.zero_grad()

        # Encode image dan teks dengan model CLIP
        image_features = model.encode_image(images)
        text_features = model.encode_text(text_tokens)

        # Normalisasi fitur (agar perbandingan similarity fair)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Hitung similarity antara image dan text
        logit_scale = model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # Label ground-truth (matching 1:1 antara image dan caption)
        ground_truth = torch.arange(len(images), dtype=torch.long, device=device)

        # Loss = rata-rata loss image2text dan text2image
        loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Cetak rata-rata loss per epoch
    print(f"Epoch {epoch+1}: Loss = {total_loss / len(dataloader)}")

# Simpan model yang sudah dilatih
torch.save(model.state_dict(), f'{project_path}/model/fine_tuned_clip_v3.pth')
