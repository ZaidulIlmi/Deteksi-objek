# Deteksi Objek — Faster R-CNN (Person & Bicycle)

Proyek praktikum deep learning untuk deteksi objek menggunakan **Faster R-CNN (ResNet50-FPN)**, di-*fine-tune* pada dataset **Pascal VOC 2012** dengan fokus pada dua kelas objek: **person** dan **bicycle**. Repo ini juga mencakup eksperimen perbandingan performa antar-*backbone* CNN (ResNet-18 vs EfficientNet-B0).

## Isi Proyek

### 1. `praktikum_deteksi.ipynb`
Notebook utama praktikum, berisi beberapa tahap:
- **Persiapan dataset** — mengunduh Pascal VOC 2012 dan menyaring hanya gambar yang memuat objek `person` dan `bicycle`.
- **Fine-tuning model** — mengganti box predictor Faster R-CNN pretrained (COCO) agar sesuai jumlah kelas baru (background, person, bicycle), lalu melatih ulang.
- **Training kilat dengan AMP** — versi training yang dioptimalkan untuk GPU (mixed precision) dengan 3 epoch, cocok dijalankan di Google Colab.
- **Evaluasi model** — menghitung mAP (mean Average Precision) menggunakan `torchmetrics`.
- **Visualisasi hasil** — memuat model hasil training dan menampilkan prediksi bounding box pada gambar uji (`test_image.jpg`), lengkap dengan label dan confidence score.
- **Grafik training loss** — disimpan sebagai `grafik_loss_lab1.png`.

### 2. `analisis_backbone_A1.py`
Skrip analisis perbandingan dua arsitektur backbone CNN:
- **ResNet-18** (dari `torchvision`)
- **EfficientNet-B0** (dari `timm`)

Mengukur dan membandingkan jumlah parameter serta latensi inferensi (rata-rata dari 100 kali forward pass) masing-masing model.

### 3. `test_image.jpg` & `grafik_loss_lab1.png`
Aset pendukung: gambar uji untuk inferensi, dan grafik hasil training loss dari eksperimen.

## Struktur Proyek

```
Deteksi objek/
├── praktikum_deteksi.ipynb     # Notebook: training, evaluasi, & inferensi Faster R-CNN
├── analisis_backbone_A1.py     # Perbandingan ResNet-18 vs EfficientNet-B0
├── test_image.jpg              # Gambar uji untuk inferensi
└── grafik_loss_lab1.png        # Grafik loss hasil training
```

## Teknologi yang Digunakan

- Python, PyTorch, Torchvision
- Faster R-CNN (ResNet50-FPN) — deteksi objek
- `timm` — model EfficientNet
- Pascal VOC 2012 — dataset
- `torchmetrics` — evaluasi mAP
- Matplotlib — visualisasi grafik & bounding box
- Mixed Precision Training (AMP) untuk akselerasi GPU

## Instalasi

```bash
git clone https://github.com/ZaidulIlmi/Deteksi-objek.git
cd "Deteksi-objek/Deteksi objek"

pip install torch torchvision timm torchmetrics tqdm matplotlib pillow
```

## Cara Menjalankan

### Menjalankan notebook praktikum
Buka `praktikum_deteksi.ipynb` di Jupyter Notebook, JupyterLab, VS Code, atau Google Colab, lalu jalankan sel secara berurutan:
1. Instalasi `torchmetrics`.
2. Persiapan & filtering dataset Pascal VOC (otomatis diunduh ke folder `./data`).
3. Training model (pilih versi CPU atau versi AMP/GPU sesuai perangkat).
4. Evaluasi mAP.
5. Inferensi pada `test_image.jpg` — memerlukan file bobot model hasil training (`.pth`) yang dihasilkan pada tahap training.

> Catatan: sel inferensi memuat bobot dari file seperti `model_deteksi_orang_sepeda.pth`, yang merupakan hasil dari proses training pada sel sebelumnya. Jalankan tahap training terlebih dahulu (atau siapkan file bobot tersebut) sebelum menjalankan sel inferensi.

### Menjalankan analisis backbone
```bash
python "analisis_backbone_A1.py"
```
Output berupa jumlah parameter dan latensi rata-rata (ms) untuk ResNet-18 dan EfficientNet-B0.

## Hasil

Training menghasilkan grafik loss per epoch (`grafik_loss_lab1.png`) serta metrik evaluasi mAP (IoU 0.50 dan IoU 0.50:0.95) yang ditampilkan langsung di output notebook.
