# 🌽 CornLeaf Guard
### Sistem Deteksi dan Analisis Tingkat Kerusakan Daun Jagung Berbasis YOLOv11 Segmentation dan HSV Thresholding

CornLeaf Guard merupakan aplikasi berbasis kecerdasan buatan yang dikembangkan untuk membantu mendeteksi dan mengestimasi tingkat kerusakan visual pada daun jagung. Aplikasi ini mengintegrasikan model **YOLOv11 Segmentation** dengan metode **HSV Color Thresholding** untuk melakukan segmentasi daun, mengidentifikasi area yang terindikasi mengalami kerusakan berdasarkan karakteristik warna, serta menghitung persentase kerusakan berdasarkan luas piksel.

Aplikasi dikembangkan menggunakan Python dan Streamlit sehingga pengguna dapat melakukan analisis gambar melalui browser tanpa perlu menjalankan proses inferensi secara manual.

## 🌐 Demo Aplikasi

**Live Application:**  
https://cornleafguard-xt5n4bphstwutpz3dcr56y.streamlit.app/

**GitHub Repository:**  
https://github.com/muhammadfadilassalim-bit/Aplikasi--Tingkat-Kerusakan-Daun-Jagung/tree/main/CornLeaf_Guard

## ✨ Fitur Utama

- **Deteksi dan Segmentasi Daun Jagung:** Menggunakan model YOLOv11 Segmentation untuk mendeteksi serta menghasilkan mask area daun jagung.
- **HSV Color Thresholding:** Mengidentifikasi area yang terindikasi mengalami kerusakan berdasarkan rentang warna HSV.
- **Dual Input:** Mendukung dua metode input gambar, yaitu Upload Foto File dan Kamera Direct.
- **Perhitungan Luas Kerusakan:** Menghitung total piksel daun, piksel yang terindikasi rusak, dan persentase kerusakan.
- **Klasifikasi Tingkat Kerusakan:** Mengelompokkan kondisi daun menjadi tiga kategori:
  - Sehat
  - Ada Kerusakan
  - Rusak Parah
- **Visualisasi Hasil Segmentasi:** Menampilkan visualisasi hasil pemrosesan gambar.
- **Rekomendasi Penanganan:** Memberikan deskripsi kondisi dan rekomendasi penanganan berdasarkan kategori kerusakan.
- **Validasi Input:** Menampilkan pesan peringatan apabila gambar yang dimasukkan bukan daun jagung atau tidak berhasil dideteksi oleh sistem.

## 🧠 Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa pemrograman utama |
| Streamlit | Framework antarmuka dan integrasi aplikasi |
| YOLOv11 Segmentation | Deteksi dan segmentasi objek daun jagung |
| OpenCV | Pengolahan dan manipulasi citra |
| HSV Color Space | Identifikasi area berdasarkan karakteristik warna |
| NumPy | Operasi array dan perhitungan piksel |
| PyTorch | Framework pendukung inferensi model |
| Streamlit Community Cloud | Hosting dan deployment aplikasi |

## ⚙️ Alur Kerja Sistem

Secara umum, proses analisis pada CornLeaf Guard terdiri dari beberapa tahapan:

1. Pengguna membuka aplikasi melalui browser.
2. Pengguna memilih metode input gambar melalui Upload Foto File atau Kamera Direct.
3. Sistem menerima dan menampilkan pratinjau gambar.
4. Pengguna menjalankan proses analisis.
5. Model YOLOv11 melakukan inferensi dan segmentasi daun jagung.
6. Sistem memperoleh mask hasil segmentasi daun.
7. OpenCV melakukan konversi warna dan HSV Thresholding untuk mengidentifikasi area yang terindikasi mengalami kerusakan.
8. Sistem menghitung total piksel daun dan piksel yang terindikasi rusak.
9. Sistem menghitung persentase kerusakan dan menentukan kategori kondisi daun.
10. Hasil analisis ditampilkan dalam bentuk visualisasi, persentase, kategori, deskripsi, dan rekomendasi penanganan.

## 📊 Kategori Tingkat Kerusakan

Aplikasi menghasilkan tiga kategori kondisi daun jagung:

| Kategori | Keterangan |
|---|---|
| Sehat | Area yang terindikasi mengalami kerusakan berada pada kategori sehat. |
| Ada Kerusakan | Ditemukan area yang terindikasi mengalami kerusakan. |
| Rusak Parah | Persentase area yang terindikasi mengalami kerusakan termasuk kategori tinggi. |

**Catatan:** Penentuan kategori dilakukan berdasarkan persentase kerusakan yang dihitung dari luas piksel. Sistem tidak melakukan diagnosis jenis penyakit atau menentukan penyebab biologis kerusakan secara spesifik.

## 🛠️ Instalasi dan Menjalankan Aplikasi

### 1. Persyaratan

Pastikan perangkat telah memiliki:

- Python yang sesuai dengan versi dependency proyek.
- pip (Python Package Installer).
- Git (opsional, untuk mengunduh repository).

### 2. Clone Repository

```bash
git clone https://github.com/muhammadfadilassalim-bit/Aplikasi--Tingkat-Kerusakan-Daun-Jagung.git
```

Masuk ke direktori aplikasi:

```bash
cd Aplikasi--Tingkat-Kerusakan-Daun-Jagung/Aplikasi_Jagung_Final
```

### 3. Membuat Virtual Environment

```bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependency

```bash
pip install -r requirements.txt
```

Pastikan juga dependency sistem yang diperlukan OpenCV tersedia sesuai konfigurasi `packages.txt`.

### 5. Memastikan File Model

Pastikan file model YOLOv11 tersedia pada lokasi berikut:

```text
models/best.pt
```

File tersebut merupakan bobot model yang digunakan untuk proses inferensi dan segmentasi daun jagung.

### 6. Menjalankan Aplikasi

Jalankan perintah berikut:

```bash
streamlit run streamlit_app.py
```

Setelah aplikasi berjalan, buka alamat lokal yang ditampilkan pada terminal, biasanya:

```text
http://localhost:8501
```

## ☁️ Deployment ke Streamlit Community Cloud

CornLeaf Guard telah di-deploy menggunakan Streamlit Community Cloud sehingga dapat diakses secara online.

Langkah deployment:

1. Pastikan seluruh source code aplikasi telah tersedia pada repository GitHub.
2. Pastikan file `models/best.pt` tersedia dan dapat diakses oleh aplikasi.
3. Pastikan `requirements.txt` dan `packages.txt` telah disesuaikan dengan dependency yang diperlukan.
4. Buka Streamlit Community Cloud.
5. Hubungkan akun GitHub.
6. Pilih repository dan branch yang digunakan.
7. Tentukan file utama aplikasi, yaitu `streamlit_app.py`.
8. Klik Deploy dan tunggu hingga proses deployment selesai.
9. Setelah berhasil, aplikasi dapat diakses melalui URL yang diberikan oleh Streamlit Community Cloud.

**Catatan deployment:**
- `streamlit_app.py` merupakan entry point aplikasi final.
- `packages.txt` digunakan untuk mendefinisikan paket sistem yang diperlukan, termasuk kebutuhan OpenCV.
- Dockerfile dari implementasi FastAPI/uvicorn sebelumnya tidak digunakan sebagai mekanisme deployment aplikasi Streamlit final ini.

## 📁 Struktur Proyek

Struktur utama aplikasi final:

```text
CornLeaf_Guard_Streamlit/
├── streamlit_app.py
├── backend/
│   ├── __init__.py
│   ├── model_loader.py
│   └── image_processing.py
├── frontend/
│   ├── __init__.py
│   ├── styles.py
│   ├── components.py
│   └── results.py
├── models/
│   └── best.pt
├── requirements.txt
├── packages.txt
└── README.md
```

Keterangan:

| File / Folder | Fungsi |
|---|---|
| `streamlit_app.py` | Entry point, antarmuka utama, dan integrasi modul aplikasi. |
| `model_loader.py` | Memuat model YOLOv11 dan mengelola resource model. |
| `image_processing.py` | Menjalankan inferensi YOLOv11, HSV Thresholding, dan perhitungan kerusakan. |
| `styles.py` | Mengatur tampilan dan CSS aplikasi. |
| `components.py` | Mengelola komponen antarmuka dan input pengguna. |
| `results.py` | Mengelola penyajian hasil analisis. |
| `models/best.pt` | File bobot model YOLOv11 Segmentation. |
| `requirements.txt` | Daftar dependency Python. |
| `packages.txt` | Daftar paket sistem yang dibutuhkan saat deployment. |

## 👥 Anggota Tim dan Kontribusi

Project CornLeaf Guard dikembangkan secara berkelompok dengan pembagian kontribusi sebagai berikut:

### 1. Muhammad Fadil Assalim
- Pengembangan dan integrasi pipeline inferensi model.
- Pelatihan model YOLOv11.
- Eksperimentasi HSV Thresholding.
- Pengembangan proses ekstraksi dan perhitungan piksel mask.
- Pengembangan backend pada implementasi aplikasi versi sebelumnya menggunakan FastAPI, termasuk middleware CORS dan integrasi Ngrok.

### 2. Vira Septiani
- Perancangan antarmuka UI/UX responsif.
- Pengembangan mekanisme dual-input melalui kamera dan upload gambar.
- Integrasi Fetch API pada implementasi frontend versi sebelumnya.

### 3. Bala Wardana Putra
- Pengujian skenario penolakan gambar non-daun jagung.
- Pengujian aplikasi dan validasi skenario penggunaan.
- Deployment menggunakan Ngrok pada implementasi aplikasi versi sebelumnya.
- Penyusunan laporan dan proposal project.

**Catatan:** Kontribusi FastAPI, Fetch API, CORS, dan Ngrok merupakan bagian dari riwayat pengembangan versi sebelumnya. Aplikasi final yang digunakan saat ini telah dikembangkan menggunakan Streamlit.

## ⚠️ Keterbatasan Sistem

Beberapa keterbatasan CornLeaf Guard yang perlu diperhatikan:

1. Sistem hanya mengestimasi tingkat kerusakan berdasarkan karakteristik warna dan luas piksel.
2. Sistem belum mampu mengidentifikasi jenis penyakit atau penyebab kerusakan daun secara spesifik.
3. Hasil HSV Thresholding dapat dipengaruhi oleh pencahayaan, bayangan, dan variasi warna daun.
4. Keberhasilan analisis bergantung pada kemampuan model dalam mendeteksi dan melakukan segmentasi daun.
5. Rekomendasi penanganan masih menggunakan aturan kondisional berdasarkan kategori tingkat kerusakan, sehingga belum mempertimbangkan jenis penyakit secara spesifik.

Oleh karena itu, hasil analisis sebaiknya digunakan sebagai alat bantu estimasi awal kondisi visual daun jagung, bukan sebagai pengganti diagnosis oleh ahli pertanian.

## 📚 Informasi Project

| Informasi | Keterangan |
|---|---|
| Nama Project | CornLeaf Guard |
| Bidang | Artificial Intelligence |
| Model | YOLOv11 Segmentation |
| Metode Pendukung | HSV Color Thresholding |
| Framework | Streamlit |
| Bahasa Pemrograman | Python |
| Deployment | Streamlit Community Cloud |
| Dataset Pelatihan | 2.500 citra daun jagung |

---

**CornLeaf Guard – AI-Based Corn Leaf Damage Detection and Analysis.**
