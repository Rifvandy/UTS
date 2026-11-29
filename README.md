# Pengumpulan Berita Bencana

Proyek UTS NLP Kelompok 3 untuk mengumpulkan artikel berita berbahasa Indonesia dari Detik.com. Artikel dikelompokkan ke dalam kategori bencana dan disimpan sebagai file CSV.

## Isi proyek

- `collect.py` — mengumpulkan data untuk dataset utama (`berita_bersih.csv`), dengan target hingga 200 artikel per kategori.
- `collect_test.py` — mengumpulkan kandidat data uji (`berita_kandidat.csv`), dengan target hingga 30 artikel per kategori. Artikel yang sudah ada di `berita_bersih.csv` akan dilewati.
- `berita_bersih.csv` — dataset utama yang sudah dikumpulkan.
- `berita_kandidat.csv` — dataset kandidat untuk pengujian yang sudah dikumpulkan.

Kategori berita: kebakaran, gempa, tsunami, banjir, longsor, karhutla, gunung meletus, puting beliung, cuaca ekstrem, dan kekeringan.

## Persiapan

Pastikan Python sudah terpasang. Buka terminal di folder proyek, lalu buat dan aktifkan virtual environment:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

Pasang pustaka yang diperlukan:

```powershell
python -m pip install requests pandas trafilatura beautifulsoup4
```

## Menjalankan program

Untuk mengumpulkan atau melanjutkan dataset utama:

```powershell
python collect.py
```

Untuk mengumpulkan atau melanjutkan kandidat data uji:

```powershell
python collect_test.py
```

Program memerlukan koneksi internet. Proses pengumpulan dapat berjalan cukup lama. Jalankan dari folder proyek agar file CSV dibaca dan disimpan di lokasi yang benar. Program menyimpan kemajuan secara berkala dan dapat dilanjutkan dengan menjalankannya kembali.

## Format dataset

File CSV memiliki kolom berikut:

| Kolom | Keterangan |
| --- | --- |
| `judul` | Judul artikel |
| `link` | URL artikel |
| `body` | Isi artikel yang sudah dibersihkan |
| `waktu` | Waktu yang tercantum pada hasil pencarian |
| `label` | Kategori bencana artikel |

## Catatan

- `collect.py` dan `collect_test.py` memiliki pengaturan jumlah target, jeda permintaan, dan batas halaman di bagian awal file. Ubah pengaturan tersebut di sana jika diperlukan.
- Pengumpulan data mengirim permintaan ke situs Detik.com. Gunakan secara wajar dan patuhi ketentuan penggunaan situs serta hak atas konten.
- Folder `venv/` berisi pustaka lokal Python dan tidak perlu dipublikasikan.
