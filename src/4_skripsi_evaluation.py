"""
4_skripsi_evaluation.py
"""

# Install package yang dibutuhkan (khusus untuk Google Colab)
!pip install open_clip_torch pandas tqdm faiss-cpu

# Import library yang diperlukan
import json
import numpy as np
import os
import torch
import open_clip
import faiss
import pickle
from PIL import Image
from tqdm import tqdm
import pandas as pd
from io import BytesIO
import requests

# Mount Google Drive ke Colab
from google.colab import drive
drive.mount('/content/drive')

# Path project di Google Drive
project_path = '/content/drive/MyDrive/Kuliah/Skripsi/Project'

# Menentukan perangkat yang digunakan (GPU jika tersedia, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = 'ViT-B-16-SigLIP2-512'

# Load model CLIP yang sudah di-finetune serta fungsi preprocess-nya
model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='webli')
model.load_state_dict(torch.load(f'{project_path}/model/fine_tuned_clip_v3_ViT-B-16-SigLIP2-512.pth', map_location=device))
model = model.to(device)
model.eval()

# Load FAISS index yang berisi vektor embedding image/text
index = faiss.read_index(f'{project_path}/model/faiss_index.index')

# Load metadata (berisi data produk, dsb)
with open(f'{project_path}/model/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

# Load ground truth (berisi pasangan query dan id relevan untuk evaluasi)
with open(f'{project_path}/dataset/ground_truth.json', 'r') as f:
    ground_truth = json.load(f)

# Parameter jumlah hasil teratas yang diambil pada pencarian
TOP_K = 20

# List untuk menyimpan metrik evaluasi seluruh query
all_precisions = []
all_recalls = []
all_f1_scores = []
all_average_precisions = []

# Fungsi pencarian berdasarkan text
def search_by_text(query, top_k=10):
    tokenizer = open_clip.get_tokenizer(model_name)
    text_tokens = tokenizer([query]).to(device)

    with torch.no_grad():
        # Encode query text menjadi embedding
        text_embedding = model.encode_text(text_tokens)
        text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
        text_embedding = text_embedding.cpu().numpy().astype('float32')

    # Cari hasil paling mirip di FAISS index
    scores, indices = index.search(text_embedding, top_k)
    results = [metadata[i] for i in indices[0]] # Ambil metadata hasil pencarian
    return results

# Fungsi pencarian berdasarkan image
def search_by_image(image_path, top_k=10):
    image = Image.open(image_path).convert('RGB')
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        # Encode gambar menjadi embedding
        image_embedding = model.encode_image(image_tensor)
        image_embedding /= image_embedding.norm(dim=-1, keepdim=True)
        image_embedding = image_embedding.cpu().numpy().astype('float32')

    # Cari hasil paling mirip di FAISS index
    scores, indices = index.search(image_embedding, top_k)
    results = [metadata[i] for i in indices[0]]
    return results

# Fungsi hitung Precision, Recall, dan F1-Score untuk hasil pencarian
def calculate_precision_recall_f1(retrieved_ids, relevant_ids):
    """
    Menghitung Precision, Recall, dan F1-Score.
    """
    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)

    true_positives = len(retrieved_set.intersection(relevant_set)) # Jumlah hasil yang benar

    if len(retrieved_set) == 0:
        precision = 0.0
    else:
        precision = true_positives / len(retrieved_set)

    if len(relevant_set) == 0:
        recall = 0.0
    else:
        recall = true_positives / len(relevant_set)

    if precision + recall == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)

    return precision, recall, f1_score

# Fungsi menghitung Average Precision (AP) untuk satu query
def calculate_average_precision(retrieved_ids, relevant_ids):
    """
    Menghitung Average Precision (AP) untuk satu kueri.
    """
    relevant_set = set(relevant_ids)
    precision_at_k = []
    true_positives = 0

    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            true_positives += 1
            precision_at_k.append(true_positives / (i + 1))

    if not precision_at_k:
        return 0.0

    return np.mean(precision_at_k)

# ===== Evaluasi untuk Query Text =====
print("--- Evaluating Text Queries ---")
for item in ground_truth['text_queries']:
    query_text = item['query']
    relevant_ids = item['relevant_ids']

    # Lakukan pencarian berdasarkan text
    search_results = search_by_text(query_text, top_k=TOP_K)
    retrieved_ids = [res['product_id'] for res in search_results]

    # Hitung metrik evaluasi
    precision, recall, f1 = calculate_precision_recall_f1(retrieved_ids, relevant_ids)
    ap = calculate_average_precision(retrieved_ids, relevant_ids)

    # Print hasil evaluasi per query
    print(f"Query: '{query_text}'")
    print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}, AP: {ap:.4f}")

    all_precisions.append(precision)
    all_recalls.append(recall)
    all_f1_scores.append(f1)
    all_average_precisions.append(ap)

# Hitung dan tampilkan rata-rata metrik seluruh query text
mean_precision = np.mean(all_precisions)
mean_recall = np.mean(all_recalls)
mean_f1_score = np.mean(all_f1_scores)
mean_average_precision = np.mean(all_average_precisions)

print("\n--- Overall Text Search Metrics ---")
print(f"Mean Precision: {mean_precision:.4f}")
print(f"Mean Recall: {mean_recall:.4f}")
print(f"Mean F1-Score: {mean_f1_score:.4f}")
print(f"Mean Average Precision (mAP): {mean_average_precision:.4f}")

# ===== Evaluasi untuk Query Image =====
print("--- Evaluating Image Queries ---")
for item in ground_truth['image_queries']:
    query_image_path = item['query_image_path']
    relevant_ids = item['relevant_ids']

    # Lakukan pencarian berdasarkan image
    search_results = search_by_image(project_path + query_image_path, top_k=TOP_K)
    retrieved_ids = [res['product_id'] for res in search_results]

    # Hitung metrik evaluasi
    precision, recall, f1 = calculate_precision_recall_f1(retrieved_ids, relevant_ids)
    ap = calculate_average_precision(retrieved_ids, relevant_ids)

    # Print hasil evaluasi per query
    print(f"Query: '{query_image_path}'")
    print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}, AP: {ap:.4f}")

    all_precisions.append(precision)
    all_recalls.append(recall)
    all_f1_scores.append(f1)
    all_average_precisions.append(ap)

# Hitung dan tampilkan rata-rata metrik seluruh query image
mean_precision = np.mean(all_precisions)
mean_recall = np.mean(all_recalls)
mean_f1_score = np.mean(all_f1_scores)
mean_average_precision = np.mean(all_average_precisions)

print("\n--- Overall Text Search Metrics ---")
print(f"Mean Precision: {mean_precision:.4f}")
print(f"Mean Recall: {mean_recall:.4f}")
print(f"Mean F1-Score: {mean_f1_score:.4f}")
print(f"Mean Average Precision (mAP): {mean_average_precision:.4f}")
