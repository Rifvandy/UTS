# Klasifikasi Berita Bencana

Proyek UTS NLP Kelompok 3. Artikel berita berbahasa Indonesia dari Detik.com dikumpulkan, dikelompokkan ke dalam 10 kategori bencana, lalu diolah menjadi fitur TF-IDF untuk tahap modeling.

Kategori: kebakaran, gempa, tsunami, banjir, longsor, karhutla, gunung meletus, puting beliung, cuaca ekstrem, dan kekeringan.

## Alur kerja

| Tahap | Isi | Lokasi |
| --- | --- | --- |
| 1. Pengumpulan data | Scraping artikel dari Detik.com | `scraping/`, hasilnya di `data/` |
| 2. EDA, pre-processing, feature engineering | Memahami data, memperbaiki label, membersihkan teks, membagi data, membuat TF-IDF | `preprocessing/` |
| 3. Modeling dan evaluasi | Membandingkan baseline, model klasik/neural, lalu evaluasi revisi v2 berbasis grouped CV | `modeling/` |

## Struktur repo

```text
UTS/
|-- data/                         # data mentah
|-- scraping/                     # skrip pengumpulan data
|-- preprocessing/                # EDA, preprocessing, feature engineering
|-- modeling/                     # modeling dan evaluasi v1/v2
|-- hasil/                        # data bersih, fitur, metrik, dan model
`-- README.md
```

Data mentah tidak pernah diubah. Semua perbaikan disimpan sebagai file baru di `hasil/`.

## Tahap 3: Modeling dan evaluasi

Notebook utama: [`modeling/UTS_NLP_Modeling_Klasifikasi_Berita_Bencana.ipynb`](modeling/UTS_NLP_Modeling_Klasifikasi_Berita_Bencana.ipynb). Notebook ini memuat perbandingan baseline, model klasik dan neural, evaluasi holdout v1, analisis kesalahan, serta stress test.

Evaluasi revisi v2 dijalankan dari sel **TAHAP 13+** di notebook melalui [`modeling/evaluasi_v2.py`](modeling/evaluasi_v2.py). Skrip mengelompokkan judul yang mirip dan menjalankan tuning 5-fold `StratifiedGroupKFold` untuk SVM, Logistic Regression, dan Multinomial Naive Bayes. Artefak v2 tersimpan di `hasil/model/model_v2.joblib`; tabel CV dan perbandingan v1/v2 ada di `hasil/model/cv_v2.csv` dan `hasil/model/perbandingan_v1_v2.csv`.

Hasil yang tercatat: Logistic Regression memperoleh macro-F1 grouped CV **0,9172 ± 0,0144** setelah perluasan C. Macro-F1 test yang dilaporkan adalah **0,9091** (bootstrap CI 95%: 0,8733–0,9393). Test sudah dibuka pada v1 dan sempat diperiksa untuk dua kandidat v2, sehingga angka test v2 bersifat eksploratif dan bukan evaluasi independen. Tahap neural CV multi-seed, ablation, CV LSA/Word2Vec, stress test sintetis yang diperluas, dan Cleanlab belum dijalankan; lihat limitasi pada bagian akhir notebook.

Untuk menjalankan v2, gunakan environment dengan `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `joblib`, dan `torch`. Cleanlab opsional untuk kandidat audit label (`pip install statsmodels cleanlab`); jika tidak tersedia, skrip menampilkan contoh confidence OOF terendah untuk tinjauan manual.

## Tahap 1: Pengumpulan data

- `collect.py` mengumpulkan dataset utama (`berita_bersih.csv`), target hingga 200 artikel per kategori.
- `collect_test.py` mengumpulkan kandidat data uji (`berita_kandidat.csv`), target hingga 30 artikel per kategori. Artikel yang sudah ada di `berita_bersih.csv` dilewati.

Pengaturan jumlah target, jeda permintaan, dan batas halaman ada di bagian awal tiap skrip.

Persiapan (PowerShell):

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install requests pandas trafilatura beautifulsoup4
```

Menjalankan:

```powershell
python collect.py
python collect_test.py
```

Program memerlukan koneksi internet dan dapat berjalan cukup lama. Kemajuan disimpan berkala, jadi proses bisa dilanjutkan dengan menjalankannya kembali. Jalankan dari folder tempat skrip dan file CSV berada agar file dibaca dan disimpan di lokasi yang benar.

Format dataset:

| Kolom | Keterangan |
| --- | --- |
| `judul` | Judul artikel |
| `link` | URL artikel |
| `body` | Isi artikel yang sudah dibersihkan |
| `waktu` | Waktu yang tercantum pada hasil pencarian |
| `label` | Kategori bencana artikel |

## Tahap 2: EDA, pre-processing, dan feature engineering

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rifvandy/UTS/blob/main/preprocessing/UTS_NLP_EDA_Preprocessing_FeatureEngineering_ringkas.ipynb)

### Cara menjalankan di Google Colab

1. Klik tombol **Open in Colab** di atas.
2. Pilih **Runtime > Run all**.
3. Notebook meng-clone repo ini sendiri, lalu membaca `data/berita_bersih.csv`, `data/berita_kandidat.csv`, dan `preprocessing/keputusan_label.csv`. Tidak ada file yang perlu di-upload manual.
4. Hasil tersimpan di folder `hasil/` pada Colab (`/content/UTS/hasil`). Unduh dari panel file di sebelah kiri jika diperlukan.

Perlu paket `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, dan `joblib`. Semuanya sudah tersedia di Colab.

### Isi notebook

1. **Setup**: mengambil repo dan memuat library.
2. **EDA** pada data mentah: struktur dan kualitas data, panjang artikel per label, kanal sumber, dan kecocokan label dengan isi artikel.
3. **Pre-processing**:
   - perbaikan label berdasarkan `keputusan_label.csv` (`buang`, `ganti`, `biarkan`),
   - pembersihan teks menjadi dua versi: `text_min` (minimal, untuk model transformer) dan `text_tfidf` (huruf kecil, tanpa tanda baca dan stopword, untuk model klasik),
   - pembuangan teks yang lebih pendek dari `MIN_CHARS`,
   - pembagian data train dan validasi 80:20 (stratified).
4. **Feature engineering**: TF-IDF yang di-`fit` hanya pada data train, lalu diterapkan ke validasi dan test.
5. **Penyimpanan hasil** ke folder `hasil/`.

Kata negasi (`tidak`, `belum`, `bukan`) sengaja tidak dihapus sebagai stopword karena mengubah makna kalimat.

### Pengaturan

| Parameter | Nilai | Keterangan |
| --- | --- | --- |
| `SEED` | 42 | supaya hasil selalu sama |
| `VAL_SIZE` | 0.2 | porsi validasi dari data train |
| `MIN_CHARS` | 200 | teks yang lebih pendek dibuang |
| `TFIDF_PARAMS` | `min_df=3, max_df=0.5, ngram_range=(1, 2)` | pengaturan TF-IDF |

### File `keputusan_label.csv`

Berisi keputusan per artikel yang dikunci dengan kolom `link`: `buang` (bukan berita bencana atau tidak membahas jenis bencana), `ganti` (isi jelas membahas jenis bencana lain, label baru ada di kolom `label_baru`), atau `biarkan`. Kolom `alasan` dan `sumber` mencatat dasar keputusan. Keputusan dibuat dengan aturan berbasis kata kunci pada judul lalu ditinjau ulang. Ini **bukan anotasi ahli**.

### Ringkasan hasil

| | Train | Validasi | Test |
| --- | --- | --- | --- |
| Artikel mentah | 2000 | - | 300 |
| Dibuang saat perbaikan label | 280 | - | 17 |
| Label diganti | 252 | - | 33 |
| Setelah pre-processing | 1376 | 344 | 283 |

Train dan validasi berasal dari 1720 artikel train yang tersisa setelah perbaikan label. Jumlah fitur TF-IDF: 27.202 kata dan frasa.

### Isi folder `hasil/`

| File | Isi |
| --- | --- |
| `train_clean.csv`, `val_clean.csv`, `test_clean.csv` | teks bersih dan label |
| `log_perbaikan_label.csv` | catatan artikel yang dibuang atau diganti labelnya |
| `fitur/X_train.npz`, `X_val.npz`, `X_test.npz` | matriks TF-IDF (format sparse) |
| `fitur/y_train.npy`, `y_val.npy`, `y_test.npy` | label dalam bentuk angka |
| `fitur/label_classes.json` | daftar nama kelas (urutan abjad = angka label) |
| `fitur/tfidf_vectorizer.joblib` | vectorizer yang sudah dilatih, untuk teks baru |

Data `test` adalah data uji akhir. Jangan dipakai untuk mencari pengaturan terbaik (tuning).

## Limitasi

- **Kualitas label.** Label berasal dari kata kunci pencarian, lalu diperbaiki dengan aturan berbasis judul dan ditinjau ulang. Pada pemeriksaan sampel acak 60 artikel, sekitar 3% jelas salah label dan 5% ambigu (mis. puting beliung vs cuaca ekstrem). Perkiraan ini kasar karena sampelnya kecil.
- **Kelas tidak seimbang.** Setelah perbaikan label, jumlah per kelas tidak lagi sama. Kelas tsunami paling sedikit.
- **Artikel kembar.** Artikel dari kejadian yang sama (mis. erupsi Anak Krakatau) bisa tersebar di train dan validasi, sehingga skor validasi bisa sedikit terlalu optimis.
- **Bias kanal dan kejadian.** Label karhutla banyak berasal dari satu kanal institusi (Polda Riau), dan beberapa kejadian diliput banyak artikel. Model bisa ikut belajar gaya bahasa kanal atau kejadian tertentu, bukan hanya jenis bencananya.
- **Data berita, bukan catatan kejadian.** Pola pada data mencerminkan cara liputan dan cara pengumpulan data, bukan frekuensi bencana yang sebenarnya.

## Catatan

- Pengumpulan data mengirim permintaan ke situs Detik.com. Gunakan secara wajar dan patuhi ketentuan penggunaan situs serta hak atas konten.
- Folder `venv/` berisi pustaka lokal Python dan tidak perlu dipublikasikan.
