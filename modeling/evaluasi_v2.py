"""Evaluasi revisi v2 berbasis grup kejadian untuk berita bencana.

PETA PROSES V2
1. Muat data dan siapkan label.
2. Bentuk grup judul serupa dan fold validasi silang.
3. Tuning tiga model dengan macro-F1.
4. Buat prediksi OOF untuk perbandingan, kalibrasi, dan audit label.
5. Latih model terpilih, evaluasi test secara eksploratif, dan stress test.
6. Bandingkan dengan v1 dan simpan artefak v2.
"""
# PUSTAKA YANG DIPAKAI
# Python menyediakan bahasa dasarnya; baris import berikut mengambil fungsi siap pakai
# agar kita tidak perlu membuat sendiri pengolah tabel, vektor teks, model, dan metrik.
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
    confusion_matrix, balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef,
    log_loss)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from statsmodels.stats.contingency_tables import mcnemar

# [1 | SETUP DATA] Temukan root proyek, tetapkan seed, muat berkas bersih,
# gabungkan train+validasi (untuk pemilihan model), dan ubah label ke angka.
# Data adalah contoh yang dipelajari model. Kolom judul/teks adalah masukan (X),
# sedangkan label adalah jawaban yang ingin dipelajari dan diprediksi (y).
# Folder proyek ditentukan dari lokasi skrip, sehingga path tetap benar meski
# skrip dijalankan dari current working directory yang berbeda.
ROOT = Path(__file__).resolve().parents[1]
# Seed menjaga proses yang melibatkan pengacakan agar dapat diulang.
SEED = 42
# read_csv membaca CSV menjadi DataFrame: tabel dengan baris dan kolom.
train = pd.read_csv(ROOT / "hasil/train_clean.csv")
val = pd.read_csv(ROOT / "hasil/val_clean.csv")
test = pd.read_csv(ROOT / "hasil/test_clean.csv")
# Train dan validasi digabung untuk pemilihan model; test tetap disimpan terpisah.
trv = pd.concat([train, val], ignore_index=True)
# Label teks diubah ke ID integer dengan urutan kelas yang konsisten.
kelas = sorted(trv.label.unique())
label2id = {c:i for i,c in enumerate(kelas)}
# map mengganti tiap nama kelas menjadi angka; to_numpy mengubah Series Pandas
# menjadi larik NumPy yang diterima banyak fungsi scikit-learn.
y_trv = trv.label.map(label2id).to_numpy()
y_test = test.label.map(label2id).to_numpy()

# [2 | GRUP KEJADIAN + FOLD]
# Sebelum menguji model, kita membuat pembagian data yang adil. Berita dari kejadian sama
# bisa memiliki judul hampir sama; jika satu masuk data latih dan salinannya masuk validasi,
# model bisa tampak pintar hanya karena mengenali berita tersebut.
# TF-IDF mengubah kata menjadi angka berdasarkan seberapa informatif kata itu di kumpulan judul.
# unigram=(1 kata) dan bigram=(pasangan 2 kata) membantu menangkap frasa seperti "banjir bandang".
v_group = TfidfVectorizer(ngram_range=(1,2)).fit_transform(trv.judul.fillna(""))
# fillna mengganti judul kosong dengan teks kosong. Cosine similarity menghasilkan skor
# kedekatan vektor (umumnya 0 sampai 1 di sini); makin besar berarti makin mirip.
sim = cosine_similarity(v_group)
# Buat sisi antarartikel hanya jika judul mirip (>0.6) dan labelnya sama.
adj = (sim > .6) & (y_trv[:,None] == y_trv[None,:])
# Matriks adj adalah peta hubungan artikel. csr_matrix menyimpan peta ini secara ringkas;
# connected_components mencari kelompok yang saling terhubung dan memberi ID grup tiap artikel.
grup = connected_components(sp.csr_matrix(adj), directed=False)[1]
# Kelompok utuh dijaga agar berita serupa tidak tersebar antara train dan validasi fold.
ukuran = pd.Series(grup).value_counts()
# Fold berarti potongan data untuk validasi silang. Lima kali pelatihan dilakukan:
# tiap kali satu fold ditahan untuk validasi dan sisanya untuk pelatihan.
# "Group" menjaga grup kejadian utuh; "Stratified" mengusahakan komposisi kelas seimbang.
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(trv, y_trv, grup))
print(f"Grup: {len(ukuran)} | terbesar: {ukuran.iloc[0]} | multi-artikel: {(ukuran>1).sum()}")
print("Fold (train,val):", [(len(a),len(b)) for a,b in cv_splits])
# Ukur kemiripan tiap judul test dengan judul trv terdekat sebagai konteks evaluasi.
v_test = TfidfVectorizer(ngram_range=(1,2)).fit(trv.judul.fillna(""))
sim_test = cosine_similarity(v_test.transform(test.judul.fillna("")),v_test.transform(trv.judul.fillna(""))).max(1)
print(f"Test dengan judul mirip train+val (cos>0.6): {(sim_test>.6).mean():.1%}")

# [3 | TUNING MODEL]
# Vectorizer mengubah teks menjadi angka karena model matematika tidak memahami kalimat mentah.
# Pipeline menjalankan vectorizer lalu classifier sebagai satu rangkaian. Ini penting saat CV:
# vocabulary dipelajari hanya dari data latih fold, bukan dari validasi (mencegah data leakage).
# SVM dan LR memakai TF-IDF; MultinomialNB memakai hitungan kata.
space = {
 # Setiap pasangan nama-parameter adalah pilihan yang boleh dicoba saat tuning.
 # min_df/max_df menyaring kata terlalu jarang/umum; ngram_range memilih panjang frasa;
 # sublinear_tf meredam efek pengulangan; C mengatur regularisasi; class_weight menangani imbalance.
 "SVM": (Pipeline([("tfidf",TfidfVectorizer()),("clf",LinearSVC(random_state=SEED))]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2),(1,3)],
    "tfidf__sublinear_tf":[True,False],"clf__C":[.1,.3,1,3,10],"clf__class_weight":[None,"balanced"]}),
 "LR": (Pipeline([("tfidf",TfidfVectorizer()),("clf",LogisticRegression(max_iter=5000))]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2),(1,3)],
    "tfidf__sublinear_tf":[True,False],"clf__C":[1,10,30,100,300,1000,3000],"clf__class_weight":[None,"balanced"]}),
 # CountVectorizer menghasilkan hitungan non-negatif yang cocok untuk MultinomialNB.
 "MNB": (Pipeline([("tfidf",CountVectorizer()),("clf",MultinomialNB())]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2)],
    "clf__alpha":[.01,.05,.1,.3,1.]})}
# X_txt adalah masukan teks. NaN berarti nilai kosong khusus di Pandas; fillna menggantinya
# dengan string kosong agar pengolah teks tidak gagal.
X_txt = trv.text_tfidf.fillna("")
# searches menyimpan hasil pencarian tiap algoritma; results menampung ringkasan untuk tabel.
searches, results = {}, []
for name,(pipe,params) in space.items():
    # RandomizedSearchCV mencoba 12 kombinasi parameter, dan mengukur tiap kombinasi di semua fold.
    # scoring=f1_macro merata-ratakan F1 per kelas agar kelas kecil tidak tenggelam oleh kelas besar.
    # n_jobs=-1 memakai core CPU yang tersedia; refit=True melatih ulang konfigurasi terbaik.
    rs=RandomizedSearchCV(pipe,params,n_iter=12,scoring="f1_macro",cv=cv_splits,
        random_state=SEED,n_jobs=-1,refit=True,return_train_score=False)
    rs.fit(X_txt,y_trv); searches[name]=rs
    # cv_results_ berisi skor semua percobaan; best_index_ menunjuk konfigurasi dengan skor tertinggi.
    z=rs.cv_results_; i=rs.best_index_
    results.append({"model":name,"cv_macro_f1":z["mean_test_score"][i],"cv_std":z["std_test_score"][i],
                    "params":str(rs.best_params_)})
    print(f"{name}: {z['mean_test_score'][i]:.4f} ± {z['std_test_score'][i]:.4f}; {rs.best_params_}")
cv_table=pd.DataFrame(results).sort_values("cv_macro_f1",ascending=False)

# [4 | PERLUAS TUNING LR]
# Hasil awal mencapai batas C=3000, sehingga diuji C lebih besar. C besar berarti regularisasi
# lebih lemah. Fold yang sama dipakai agar skor tetap dapat dibandingkan.
# Regularisasi membatasi kompleksitas model untuk mengurangi risiko terlalu hafal data latih.
# Karena C adalah kebalikan kekuatan regularisasi, C besar memberi pembatasan lebih kecil.
lr0=searches["LR"].best_estimator_
lr_exp=[]
for C in [3000,10000,30000]:
    # clone menyalin rancangan model tanpa status hasil pelatihan sebelumnya.
    # set_params mengubah C saja; pipeline dan parameter terbaik lain tetap dipertahankan.
    sc=cross_val_score(clone(lr0).set_params(clf__C=C),X_txt,y_trv,cv=cv_splits,
                       scoring="f1_macro",n_jobs=1)
    lr_exp.append((float(sc.mean()),float(sc.std()),C))
    print(f"LR perluasan C={C}: {sc.mean():.4f} ± {sc.std():.4f}")
# Tuple berisi (rata-rata F1, simpangan baku, C); max memilih rata-rata F1 tertinggi.
best_lr=max(lr_exp)
if best_lr[2] != 3000:
    searches["LR"].best_estimator_=clone(lr0).set_params(clf__C=best_lr[2])
    searches["LR"].best_estimator_.fit(X_txt,y_trv)
    searches["LR"].best_params_={**searches["LR"].best_params_,"clf__C":best_lr[2]}
    cv_table.loc[cv_table.model=="LR",["cv_macro_f1","cv_std","params"]]=[
        best_lr[0],best_lr[1],str(searches["LR"].best_params_)]
    cv_table=cv_table.sort_values("cv_macro_f1",ascending=False).reset_index(drop=True)

# [5 | PREDIKSI OOF]
# Setiap artikel diprediksi oleh model yang tidak pernah dilatih memakai artikel tersebut.
# OOF adalah singkatan out-of-fold. Semua prediksi OOF digabung sehingga tiap contoh memiliki
# prediksi "seolah-olah" berasal dari data baru; ini berguna untuk analisis kesalahan yang lebih adil.
oof={n:cross_val_predict(rs.best_estimator_,X_txt,y_trv,cv=cv_splits,method="predict")
     for n,rs in searches.items()}
best_classic=cv_table.iloc[0].model
pred_oof=oof[best_classic]
if "SVM" in searches:
    # SVM menghasilkan skor keputusan, bukan peluang kelas. Kalibrasi mempelajari pemetaan skor
    # ke peluang (misalnya 0.8) agar keyakinan model dapat dianalisis.
    # Prediksi OOF memakai fold luar, sedangkan cv=3 memasang kalibrasi di dalam fold tersebut.
    base=searches["SVM"].best_estimator_
    cal=CalibratedClassifierCV(base,cv=3)
    P_oof=cross_val_predict(cal,X_txt,y_trv,cv=cv_splits,method="predict_proba",n_jobs=-1)
else: P_oof=None

def ci_macro(p,y,n=2000,seed=SEED):
    # Bootstrap mengulang pengambilan contoh test dengan pengembalian: contoh yang sama boleh terambil
    # lebih dari sekali. 2000 pengulangan memberi kumpulan skor; persentil 2.5/97.5 membentuk
    # perkiraan rentang 95%, bukan jaminan matematis bahwa skor masa depan pasti berada di dalamnya.
    rng=np.random.default_rng(seed); vals=[]
    for ix in rng.integers(0,len(y),(n,len(y))):
        vals.append(f1_score(y[ix],p[ix],average="macro",zero_division=0))
    return np.percentile(vals,[2.5,97.5])

# [6 | PILIH, LATIH ULANG, EVALUASI TEST]
# Pilih skor grouped-CV tertinggi dan latih ulang pada seluruh trv sebelum memprediksi test.
# Skor test eksploratif karena test yang sama telah dilihat pada evaluasi v1.
# best_estimator_ adalah pipeline dengan parameter terbaik. fit mempelajari pola dari semua trv;
# predict menerapkan pola tersebut ke teks test. Test tidak dipakai untuk memilih parameter.
final=searches[best_classic].best_estimator_
final.fit(X_txt,y_trv)
p_test=final.predict(test.text_tfidf.fillna(""))
test_f1=f1_score(y_test,p_test,average="macro")
test_ci=ci_macro(p_test,y_test)
print("\nV2 terpilih:",best_classic,"| CV macro-F1:",round(float(cv_table.iloc[0].cv_macro_f1),4))
print("V2 test macro-F1:",round(test_f1,4),"| bootstrap 95% CI:",np.round(test_ci,4),"| accuracy:",round(accuracy_score(y_test,p_test),4))
print(classification_report(y_test,p_test,target_names=kelas,digits=3,zero_division=0))
# Laporan per kelas menunjukkan precision (ketepatan prediksi kelas), recall (berapa banyak
# contoh kelas ditemukan), dan F1 gabungan keduanya. Confusion matrix merinci label benar vs prediksi.
print("Confusion matrix:\n",confusion_matrix(y_test,p_test))

# [7 | ANALISIS TAMBAHAN]
# McNemar membandingkan pasangan hasil benar/salah dari dua model pada artikel yang sama.
# Uji ini menyorot kasus ketika hanya satu dari dua model yang benar; kasus ketika keduanya sama
# tidak menentukan keunggulan relatif. OOF dipakai supaya contoh tidak dinilai oleh model pelatihnya.
if best_classic != "SVM":
    q=oof["SVM"]
else:
    second=next((n for n in cv_table.model if n != best_classic),None)
    q=oof[second] if second else pred_oof
table=[[int(((pred_oof==y_trv)&(q==y_trv)).sum()),int(((pred_oof==y_trv)&(q!=y_trv)).sum())],
       [int(((pred_oof!=y_trv)&(q==y_trv)).sum()),int(((pred_oof!=y_trv)&(q!=y_trv)).sum())]]
print("OOF McNemar table:",table,"| exact:",mcnemar(table,exact=True))
if P_oof is not None:
    # Confidence adalah probabilitas kelas tertinggi; corr menyatakan apakah prediksi itu benar.
    conf=P_oof.max(1); corr=P_oof.argmax(1)==y_trv
    # ECE membagi confidence menjadi 10 rentang, lalu merata-ratakan selisih confidence dan akurasi
    # pada rentang tersebut. Log-loss menilai probabilitas; metrik lain menilai kualitas kelas prediksi.
    ece=sum(((conf>lo)&(conf<=hi)).mean()*abs(corr[(conf>lo)&(conf<=hi)].mean()-conf[(conf>lo)&(conf<=hi)].mean())
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]) if ((conf>lo)&(conf<=hi)).any())
    print("SVM calibrated OOF | logloss",round(log_loss(y_trv,P_oof),4),"ECE",round(float(ece),4),
          "balanced acc",round(balanced_accuracy_score(y_trv,P_oof.argmax(1)),4),
          "kappa",round(cohen_kappa_score(y_trv,P_oof.argmax(1)),4),"MCC",round(matthews_corrcoef(y_trv,P_oof.argmax(1)),4))

# [8 | KANDIDAT AUDIT LABEL]
# Label asli dengan probabilitas rendah menjadi kandidat tinjauan manusia, bukan bukti label salah.
# Tidak ada label yang diubah otomatis.
if P_oof is not None:
    try:
        # Cleanlab mengurutkan contoh yang berpotensi memiliki label bermasalah dari probabilitas OOF.
        from cleanlab.filter import find_label_issues
        issue_ix=find_label_issues(labels=y_trv,pred_probs=P_oof,return_indices_ranked_by="self_confidence")
        issue_method="cleanlab"
    except ImportError:
        # Jika pustaka opsional tidak terpasang, urutkan berdasarkan peluang label asli yang terendah.
        issue_ix=np.argsort(P_oof[np.arange(len(y_trv)),y_trv])
        issue_method="fallback: confidence OOF terendah (cleanlab tidak terpasang)"
    review=trv.iloc[issue_ix[:40]][["judul","label"]].copy()
    review["prediksi_OOF"]=[kelas[i] for i in P_oof[issue_ix[:40]].argmax(1)]
    print("\nKandidat audit label:",issue_method); print(review.to_string(index=False))

# [9 | STRESS TEST]
# Ubah satu aspek masukan pada satu waktu dan amati F1 untuk mengukur sensitivitas model.
# Ini bukan pengukuran akurasi produksi; ini eksperimen diagnostik untuk mengetahui informasi
# apa yang mungkin dipakai model dalam membuat prediksi.
# Stopword Indonesia sederhana ini hanya dipakai saat eksperimen prediksi judul.
STOPWORDS=set(("yang dan di ke dari ini itu untuk pada dengan adalah dalam akan juga atau oleh karena sebagai telah sudah saat ada para tersebut kata ujar katanya mengatakan menurut hingga sampai sebuah satu dua serta namun tetapi sedangkan agar supaya jika bila ketika setelah sebelum antara lebih kepada terhadap dapat bisa hal yaitu yakni dia ia mereka kami kita saya anda nya pun lah kah sangat sekitar bagi seperti sejumlah banyak").split())
def clean_title(s):
    # lower menyamakan kapitalisasi; regex membuang tanda baca; stopword umum dibuang agar
    # eksperimen menguji seberapa informatif kata-kata utama pada judul.
    import re
    return " ".join(w for w in re.sub(r"[^a-z0-9\s]"," ",str(s).lower()).split() if w not in STOPWORDS)
p_title=final.predict(test.judul.fillna("").map(clean_title))
clean_idx=sim_test<.6
print("\nJudul saja F1:",round(f1_score(y_test,p_title,average="macro"),4),
      "| test tanpa kembaran n:",int(clean_idx.sum()),"F1:",round(f1_score(y_test[clean_idx],p_test[clean_idx],average="macro"),4) if clean_idx.any() else np.nan)
locs=set("aceh sumatera riau kalimantan nepal ntt bandung sukabumi bogor semeru jakarta maluku los angeles".split())
def mask_loc(s):
    # Regex mencari nama dalam daftar lokasi (panjang lebih dulu agar nama majemuk cocok)
    # dan menggantinya dengan token umum LOK; lalu kita lihat apakah skor berubah.
    import re
    return re.sub(r"\b(?:"+"|".join(map(re.escape,sorted(locs,key=len,reverse=True)))+r")\b","LOK",str(s),flags=re.I)
masked=final.predict(test.text_tfidf.fillna("").map(mask_loc))
upper=final.predict(test.text_tfidf.fillna("").str.upper())
print("Mask lokasi F1:",round(f1_score(y_test,masked,average="macro"),4),
      "| uppercase F1:",round(f1_score(y_test,upper,average="macro"),4))

# [10 | PERBANDINGAN + PENYIMPANAN]
# Gabungkan skor v1 yang dicatat tetap dengan hasil v2, lalu simpan tabel dan model terpilih.
# Nilai v1 ditulis manual sebagai pembanding historis. Perhatikan bahwa cara evaluasi v1 dan
# grouped CV v2 berbeda, jadi angkanya perlu dibaca bersama kolom versi/pemilihan.
v1_model="BiLSTM + Attention (init Word2Vec)"
v1_val=.9404314174350057; v1_test=.899179782068224
v1_classic={"SVM":.9046,"LR":.9021,"MNB":.8764}
v1_test_classic={"SVM":.9422,"LR":.9285,"MNB":.9052}
comparison=pd.DataFrame([{"model":n,"v1_validation_macro_f1":v1_classic[n],
    "v2_groupCV_macro_f1":float(cv_table.set_index("model").loc[n,"cv_macro_f1"]),
    "v1_test_macro_f1":v1_test_classic[n]} for n in v1_classic])
comparison=pd.concat([comparison,pd.DataFrame([
 {"model":v1_model,"v1_validation_macro_f1":v1_val,"v2_groupCV_macro_f1":np.nan,"v1_test_macro_f1":v1_test},
 {"model":f"v2 final: {best_classic}","v1_validation_macro_f1":np.nan,"v2_groupCV_macro_f1":float(cv_table.iloc[0].cv_macro_f1),"v1_test_macro_f1":np.nan}])],ignore_index=True)
comparison["versi/pemilihan"]="v1 holdout vs v2 grouped CV; test v2 eksploratif"
comparison["v2_test_macro_f1"]=np.nan
comparison.loc[comparison.model==f"v2 final: {best_classic}","v2_test_macro_f1"]=test_f1
print("\nPerbandingan v1/v2 (v2 test eksploratif, bukan estimasi independen):\n",comparison.to_string(index=False))
# Mode "w" membuat/menimpa file keluaran; encoding UTF-8 menjaga teks Indonesia terbaca benar.
with open(ROOT/"hasil/model/cv_v2.csv","w",encoding="utf-8",newline="") as f:
    cv_table.to_csv(f,index=False,lineterminator="\n")
with open(ROOT/"hasil/model/perbandingan_v1_v2.csv","w",encoding="utf-8",newline="") as f:
    comparison.to_csv(f,index=False,lineterminator="\n")
# Joblib menyimpan objek model/pipeline dan metadata agar dapat digunakan kembali.
joblib_path=ROOT/"hasil/model/model_v2.joblib"
import joblib
classes=kelas
# Simpan metadata dan model bersama agar pemakai berikutnya tahu versi, kelas, dan cara model dipilih.
artifact={"version":"v2","model_name":best_classic,"classes":classes,"model":final,
          "selection":"5-fold StratifiedGroupKFold macro-F1","cv_macro_f1":float(cv_table.iloc[0].cv_macro_f1),
          "test_macro_f1_exploratory":float(test_f1),"test_ci95_exploratory":test_ci.tolist(),
          "note":"Test v1 sudah pernah dilihat; v2 test bersifat eksploratif."}
joblib.dump(artifact,joblib_path,compress=3)
# Muat artefak kembali dan verifikasi prediksinya sama dengan sebelum penyimpanan.
loaded=joblib.load(joblib_path)
assert np.array_equal(loaded["model"].predict(test.text_tfidf.fillna("")),p_test)
print("Artefak v2 tersimpan dan reload identik:",joblib_path)
