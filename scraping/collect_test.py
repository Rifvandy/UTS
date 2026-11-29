import os
import re
import time
import requests
import pandas as pd
import trafilatura
from bs4 import BeautifulSoup

# ====== PENGATURAN UTAMA ======
MODE = "test"           # "train" = data training, "test" = calon data test

if MODE == "train":
    TARGET_PER_LABEL = 200              # 10 label x 200 = sekitar 2000 artikel
    OUTPUT = "data/berita_bersih.csv"
    TRAIN_FILE = None                   # tidak ada yang dikecualikan
else:
    TARGET_PER_LABEL = 30                # 10 label x 30 = sekitar 300 artikel
    OUTPUT = "data/berita_kandidat.csv"
    TRAIN_FILE = "data/berita_bersih.csv"    # artikel training akan dilewati

MAX_PAGES = 99           # batas halaman pencarian per kata kunci
SLEEP = 1                # jeda antar request (detik); naikkan ke 2-3 jika sering gagal
MIN_BODY = 300           # isi berita minimal (karakter) setelah dibersihkan
SAVE_EVERY = 25          # simpan ke CSV tiap sekian artikel baru
# ==============================

SEARCH_URL = "https://www.detik.com/search/searchall"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    )
}
COLUMNS = ["judul", "link", "body", "waktu", "label"]

ALLOWED_HOSTS = {"news.detik.com", "sport.detik.com"}
BAD_PATH = re.compile(r"/(search|foto-news|video|20detik)(/|\?|$)")

DROP_LINE = re.compile(
    r"^(baca juga|simak video|lihat video|saksikan|tonton video|advertisement|scroll to continue)",
    re.IGNORECASE,
)
AUTHOR_CODE = re.compile(r"^\(\s*[a-z]{2,5}\s*/\s*[a-z]{2,5}\s*\)$", re.IGNORECASE)
CITY_PREFIX = re.compile(r"^[A-Za-z .]{2,30}\s-$")

categories = {
    "kebakaran": [
        "kebakaran", "kebakaran permukiman", "kebakaran gedung",
        "kebakaran pabrik", "kebakaran pasar", "damkar padamkan api",
    ],
    "gempa": [
        "gempa bumi", "gempa magnitudo", "gempa BMKG",
        "gempa susulan", "gempa dirasakan", "korban gempa",
    ],
    "tsunami": [
        "tsunami", "peringatan dini tsunami", "gelombang tsunami",
        "potensi tsunami BMKG", "sirine tsunami", "mitigasi tsunami",
    ],
    "banjir": [
        "banjir", "banjir bandang", "banjir rob",
        "banjir luapan sungai", "korban banjir", "tanggul jebol",
    ],
    "longsor": [
        "tanah longsor", "longsor", "longsor timbun rumah",
        "korban longsor", "longsor jalan tertutup", "pergerakan tanah",
    ],
    "karhutla": [
        "karhutla", "kebakaran hutan", "kebakaran lahan gambut",
        "titik api", "kabut asap karhutla", "hotspot kebakaran hutan",
    ],
    "gunung meletus": [
        "gunung meletus", "erupsi gunung", "gunung api status awas",
        "letusan gunung", "abu vulkanik", "PVMBG gunung",
    ],
    "puting beliung": [
        "puting beliung", "angin puting beliung", "angin kencang rumah rusak",
        "angin topan", "rumah rusak diterjang angin", "puting beliung porak-porandakan",
    ],
    "cuaca ekstrem": [
        "cuaca ekstrem", "peringatan dini cuaca ekstrem", "hujan lebat angin kencang",
        "gelombang tinggi", "badai", "BMKG peringatan cuaca",
    ],
    "kekeringan": [
        "kekeringan", "musim kemarau", "krisis air bersih",
        "kekeringan lahan pertanian", "sumur kering", "dropping air bersih",
    ],
}

# Judul yang memuat kata ini dianggap ambigu untuk label tersebut
# (kategori bisa tumpang tindih) dan DILEWATI, bukan dipaksa masuk satu label.
AMBIGUOUS = {
    "kebakaran": ["hutan", "lahan", "karhutla"],
    "gempa": ["tsunami"],
    "banjir": ["longsor"],
    "longsor": ["banjir"],
    "cuaca ekstrem": ["puting beliung"],
}


def conflicts(label, judul):
    j = str(judul).lower()
    return any(term in j for term in AMBIGUOUS.get(label, []))


def valid_link(url):
    """Hanya artikel berita teks; buang halaman video, foto, dan pencarian."""
    m = re.match(r"https://([^/]+)(/.*)?$", str(url))
    if not m:
        return False
    host, path = m.group(1), m.group(2) or "/"
    return host in ALLOWED_HOSTS and not BAD_PATH.search(path)


def clean_body(text):
    """Buang 'Baca juga', 'Simak Video', kode penulis, dan awalan kota."""
    out = []
    for line in str(text).split("\n"):
        core = line.strip().strip("| ").strip()
        if not core:
            continue
        if DROP_LINE.match(core) or AUTHOR_CODE.match(core):
            continue
        if not out and CITY_PREFIX.match(core):  # contoh: "Jakarta -"
            continue
        out.append(core)
    return "\n".join(out)


def parse_card(article):
    link_tag = article.select_one("h3 a") or article.find("a")
    if not link_tag:
        return None
    link = link_tag.get("href")
    if not valid_link(link):
        return None
    judul = link_tag.get_text(strip=True)
    if not judul:
        return None
    date_div = article.find("div", class_="media__date")
    span = date_div.find("span") if date_div else None
    waktu = span.get("title") if span else None
    return {"judul": judul, "link": link, "waktu": waktu}


def search(query, page):
    params = {
        "query": query,
        "siteid": 3,
        "sortby": "time",
        "sorttime": 0,
        "page": page,
    }
    try:
        r = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
    except Exception as e:
        print(f"  halaman {page} gagal -> {e}")
        return None  # None = error, [] = halaman kosong

    soup = BeautifulSoup(r.text, "html.parser")
    results = []
    for article in soup.find_all("article"):
        item = parse_card(article)
        if item:
            results.append(item)
    return results


def get_body(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        return clean_body(trafilatura.extract(r.text) or "")
    except Exception:
        return ""


def save(data):
    pd.DataFrame(data, columns=COLUMNS).to_csv(
        OUTPUT, index=False, encoding="utf-8-sig"
    )


def main():
    if TRAIN_FILE and OUTPUT == TRAIN_FILE:
        raise SystemExit("OUTPUT tidak boleh sama dengan TRAIN_FILE")

    data, seen_links, seen_titles = [], set(), set()
    counts = {label: 0 for label in categories}

    # Lanjutkan dari file sebelumnya jika ada (aman dihentikan lalu dijalankan ulang).
    # Baris dengan label yang sudah tidak ada di 'categories' (misal olahraga,
    # terorisme) dibuang, baris label yang masih sama dipakai ulang.
    if os.path.exists(OUTPUT):
        old = pd.read_csv(OUTPUT)
        n_old = len(old)
        old = old[old["label"].isin(categories)]
        data = old[COLUMNS].to_dict("records")
        seen_links = set(old["link"])
        seen_titles = set(old["judul"])
        for label in old["label"]:
            counts[label] += 1
        print(f"Melanjutkan dari {OUTPUT}: {len(data)} dipakai ulang, "
              f"{n_old - len(old)} dibuang (label lama)")

    # Mode test: kecualikan semua artikel yang sudah ada di data training
    if TRAIN_FILE:
        if os.path.exists(TRAIN_FILE):
            tr = pd.read_csv(TRAIN_FILE)
            seen_links |= set(tr["link"])
            seen_titles |= set(tr["judul"])
            print(f"Mengecualikan {len(tr)} artikel dari {TRAIN_FILE}")
        else:
            print(f"PERINGATAN: {TRAIN_FILE} tidak ditemukan, tidak ada yang dikecualikan")

    new_since_save = 0

    for label, keywords in categories.items():
        for kw in keywords:
            if counts[label] >= TARGET_PER_LABEL:
                break
            print(f"[{label}] mencari: {kw}  ({counts[label]}/{TARGET_PER_LABEL})")
            stagnant = 0

            for page in range(1, MAX_PAGES + 1):
                if counts[label] >= TARGET_PER_LABEL:
                    break

                results = search(kw, page)
                if results is None:       # error jaringan: lewati halaman ini
                    time.sleep(SLEEP * 3)
                    continue
                if not results:           # halaman kosong: kata kunci habis
                    break

                added = 0
                for item in results:
                    if counts[label] >= TARGET_PER_LABEL:
                        break
                    if item["link"] in seen_links or item["judul"] in seen_titles:
                        continue
                    # Judul ambigu dilewati TANPA ditandai 'sudah dilihat',
                    # supaya masih bisa masuk label lain (misal karhutla)
                    if conflicts(label, item["judul"]):
                        continue
                    seen_links.add(item["link"])
                    seen_titles.add(item["judul"])

                    body = get_body(item["link"])
                    if len(body) < MIN_BODY:
                        continue

                    data.append({
                        "judul": item["judul"],
                        "link": item["link"],
                        "body": body,
                        "waktu": item["waktu"],
                        "label": label,
                    })
                    counts[label] += 1
                    added += 1
                    new_since_save += 1
                    if new_since_save >= SAVE_EVERY:
                        save(data)
                        new_since_save = 0
                    time.sleep(SLEEP)

                print(f"  halaman {page}: +{added} baru")
                stagnant = stagnant + 1 if added == 0 else 0
                if stagnant >= 3:         # 3 halaman berturut-turut tanpa tambahan
                    break
                time.sleep(SLEEP)

    save(data)
    df = pd.DataFrame(data, columns=COLUMNS)
    print(f"\nSelesai: {len(df)} artikel tersimpan di {OUTPUT}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()