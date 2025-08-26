"""
1_skripsi_convert_response_products_to_csv.py
"""

import json
import csv

# Membaca file JSON yang berisi response produk dari path yang sudah ditentukan
response = json.loads(open('/content/response-all-products-14-06-2025.json').read())
# Ambil list produk dari response
products = response['data']['products']

# Siapkan list kosong untuk menampung baris data yang akan ditulis ke CSV
rows = []

# Loop setiap produk dalam data
for product in products:
    # Ambil id produk
    product_id = product['id']
    # Ambil nama produk, jika ada, dan hilangkan koma supaya aman di CSV
    product_name = product['name'].replace(',', '') if 'name' in product else ""
    # Ambil nama brand produk, jika ada, dan hilangkan koma
    brand_name = product['brand']['name'].replace(',', '') if 'brand' in product and product['brand'] else ""
    # Ambil nama toko, jika ada, dan hilangkan koma
    store_name = product['store']['name'].replace(',', '') if 'store' in product and product['store'] else ""
    # Gabungkan informasi jadi caption sederhana
    caption = f"{product_name} by {brand_name} from {store_name}"

    # Cari gambar utama produk (thumbnail jika ada, kalau tidak ambil gambar pertama)
    main_image_url = ""
    if 'files' in product and product['files']:
        # Cari file yang variant-nya "thumbnail"
        thumbnail_imgs = [f for f in product['files'] if f.get('variant') == 'thumbnail']
        # Ambil gambar thumbnail pertama, atau gambar pertama jika tidak ada thumbnail
        main_image = thumbnail_imgs[0] if thumbnail_imgs else product['files'][0]
        main_image_url = main_image.get('value', "")

    # Tambahkan data utama produk ke rows jika ada gambar
    if main_image_url:
        rows.append({
            "image_url": main_image_url,
            "caption": caption,
            "detail_id": "null",      # Untuk produk utama, detail_id diisi "null"
            "product_id": product_id
        })

    # Cek apakah produk punya "details" (misal: variasi/varian)
    for detail in product.get('details', []):
        detail_image_url = ""
        # Jika detail punya gambar, cari thumbnail-nya
        if 'files' in detail and detail['files']:
            thumbnail_imgs = [f for f in detail['files'] if f.get('variant') == 'thumbnail']
            detail_image = thumbnail_imgs[0] if thumbnail_imgs else detail['files'][0]
            detail_image_url = detail_image.get('value', "")

        # Tambahkan data detail produk ke rows jika ada gambar
        if detail_image_url:
            rows.append({
                "image_url": detail_image_url,
                "caption": caption,
                "detail_id": detail['id'],
                "product_id": product_id
            })

# Setelah semua data siap, tulis ke file CSV
csv_file = 'products.csv'
with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
    # Definisikan header kolom sesuai dengan struktur data
    writer = csv.DictWriter(f, fieldnames=['image_url', 'caption', 'detail_id', 'product_id'])
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

# Tampilkan pesan selesai
print(f"Selesai! File CSV disimpan sebagai {csv_file}")
