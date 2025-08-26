"""
3_skripsi_faiss_db_search_function.py
"""

!pip install open_clip_torch pandas tqdm faiss-cpu

from google.colab import drive
drive.mount('/content/drive')

import os
import torch
import open_clip
import faiss
import pickle
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np
from io import BytesIO
import requests

project_path = '/content/drive/MyDrive/Kuliah/Skripsi/Project'

# Tentukan perangkat (GPU atau CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = 'ViT-B-16-SigLIP2-512'

# Muat model dan fungsi preprocessing
model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='webli')
model.load_state_dict(torch.load(f'{project_path}/model/fine_tuned_clip_v3_ViT-B-16-SigLIP2-512.pth', map_location=device))
model = model.to(device)
model.eval()

import time

# Muat data produk
df = pd.read_csv(f'{project_path}/dataset/products.csv')

# Siapkan list untuk menyimpan embedding dan metadata
image_embeddings = []
metadata = []
batch_delay_size = 20

for idx, row in tqdm(df.iterrows(), total=len(df)):
  if idx % batch_delay_size == 0 and idx > 0:
    time.sleep(1)

  try:
    response = requests.get(row['image_url'])
    image = Image.open(BytesIO(response.content)).convert('RGB')
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(image_tensor)
        embedding /= embedding.norm(dim=-1, keepdim=True)
        image_embeddings.append(embedding.cpu().numpy())
        metadata.append({'image_url': row['image_url'], 'caption': row['caption'], 'detail_id': row['detail_id'], 'product_id': row['product_id']})
  except Exception as e:
    print(f"Error processing image at index {idx} - {row['image_url']}: {e}")

# Konversi list embedding menjadi array NumPy
image_embeddings = np.vstack(image_embeddings).astype('float32')

# Bangun indeks FAISS
index = faiss.IndexFlatIP(image_embeddings.shape[1])
index.add(image_embeddings)

# Simpan indeks FAISS
faiss.write_index(index, f'{project_path}/model/faiss_index.index')

# Simpan metadata
with open(f'{project_path}/model/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

# Jika ingin menggunakan index yang sudah ada
# Muat indeks FAISS
index = faiss.read_index(f'{project_path}/model/faiss_index.index')

# Muat metadata
with open(f'{project_path}/model/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

def search_by_text(query, top_k=10):
    tokenizer = open_clip.get_tokenizer(model_name)
    text_tokens = tokenizer([query]).to(device)

    with torch.no_grad():
        text_embedding = model.encode_text(text_tokens)
        text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
        text_embedding = text_embedding.cpu().numpy().astype('float32')

    scores, indices = index.search(text_embedding, top_k)
    results = [metadata[i] for i in indices[0]]
    return results

def search_by_image(image_path, top_k=10):
    image = Image.open(image_path).convert('RGB')
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_embedding = model.encode_image(image_tensor)
        image_embedding /= image_embedding.norm(dim=-1, keepdim=True)
        image_embedding = image_embedding.cpu().numpy().astype('float32')

    scores, indices = index.search(image_embedding, top_k)
    results = [metadata[i] for i in indices[0]]
    return results

# Pencarian Teks
query = "vacuum cleaner"
results = search_by_text(query)

for result in results:
    print(f"Caption: {result['caption']}")
    print(f"Image URL: {result['image_url']}\n")
    print(f"Product ID: {result['product_id']}\n")
    print(f"Varian ID: {result['detail_id']}\n")

# Pencarian Gambar
image_path = f'{project_path}/image_queries/3_vacuum_cleaner.jpg'
results = search_by_image(image_path)

for result in results:
    print(f"Caption: {result['caption']}")
    print(f"Image URL: {result['image_url']}\n")
    print(f"Product ID: {result['product_id']}\n")
    print(f"Varian ID: {result['detail_id']}\n")