"""Evaluasi revisi v2 berbasis grup kejadian untuk berita bencana."""
from pathlib import Path
import json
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
from scipy.stats import randint, loguniform
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
train = pd.read_csv(ROOT / "hasil/train_clean.csv")
val = pd.read_csv(ROOT / "hasil/val_clean.csv")
test = pd.read_csv(ROOT / "hasil/test_clean.csv")
trv = pd.concat([train, val], ignore_index=True)
kelas = sorted(trv.label.unique())
label2id = {c:i for i,c in enumerate(kelas)}
y_trv = trv.label.map(label2id).to_numpy()
y_test = test.label.map(label2id).to_numpy()

# Grup terhubung dari judul dengan kelas sama; 0,6 memberi grup terbesar 9 di data ini.
v_group = TfidfVectorizer(ngram_range=(1,2)).fit_transform(trv.judul.fillna(""))
sim = cosine_similarity(v_group)
adj = (sim > .6) & (y_trv[:,None] == y_trv[None,:])
grup = connected_components(sp.csr_matrix(adj), directed=False)[1]
ukuran = pd.Series(grup).value_counts()
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(trv, y_trv, grup))
print(f"Grup: {len(ukuran)} | terbesar: {ukuran.iloc[0]} | multi-artikel: {(ukuran>1).sum()}")
print("Fold (train,val):", [(len(a),len(b)) for a,b in cv_splits])
v_test = TfidfVectorizer(ngram_range=(1,2)).fit(trv.judul.fillna(""))
sim_test = cosine_similarity(v_test.transform(test.judul.fillna("")),v_test.transform(trv.judul.fillna(""))).max(1)
print(f"Test dengan judul mirip train+val (cos>0.6): {(sim_test>.6).mean():.1%}")

# Seluruh preprocessing TF-IDF berada di dalam Pipeline dan di-fit per fold.
space = {
 "SVM": (Pipeline([("tfidf",TfidfVectorizer()),("clf",LinearSVC(random_state=SEED))]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2),(1,3)],
    "tfidf__sublinear_tf":[True,False],"clf__C":[.1,.3,1,3,10],"clf__class_weight":[None,"balanced"]}),
 "LR": (Pipeline([("tfidf",TfidfVectorizer()),("clf",LogisticRegression(max_iter=5000))]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2),(1,3)],
    "tfidf__sublinear_tf":[True,False],"clf__C":[1,10,30,100,300,1000,3000],"clf__class_weight":[None,"balanced"]}),
 "MNB": (Pipeline([("tfidf",CountVectorizer()),("clf",MultinomialNB())]),
   {"tfidf__min_df":[2,3,5],"tfidf__max_df":[.5,.8],"tfidf__ngram_range":[(1,1),(1,2)],
    "clf__alpha":[.01,.05,.1,.3,1.]})}
X_txt = trv.text_tfidf.fillna("")
searches, results = {}, []
for name,(pipe,params) in space.items():
    rs=RandomizedSearchCV(pipe,params,n_iter=12,scoring="f1_macro",cv=cv_splits,
        random_state=SEED,n_jobs=-1,refit=True,return_train_score=False)
    rs.fit(X_txt,y_trv); searches[name]=rs
    z=rs.cv_results_; i=rs.best_index_
    results.append({"model":name,"cv_macro_f1":z["mean_test_score"][i],"cv_std":z["std_test_score"][i],
                    "params":str(rs.best_params_)})
    print(f"{name}: {z['mean_test_score'][i]:.4f} ± {z['std_test_score'][i]:.4f}; {rs.best_params_}")
cv_table=pd.DataFrame(results).sort_values("cv_macro_f1",ascending=False)

# LR mencapai batas atas grid C awal (3000), jadi perluas sebelum memilih model.
lr0=searches["LR"].best_estimator_
lr_exp=[]
for C in [3000,10000,30000]:
    sc=cross_val_score(clone(lr0).set_params(clf__C=C),X_txt,y_trv,cv=cv_splits,
                       scoring="f1_macro",n_jobs=1)
    lr_exp.append((float(sc.mean()),float(sc.std()),C))
    print(f"LR perluasan C={C}: {sc.mean():.4f} ± {sc.std():.4f}")
best_lr=max(lr_exp)
if best_lr[2] != 3000:
    searches["LR"].best_estimator_=clone(lr0).set_params(clf__C=best_lr[2])
    searches["LR"].best_estimator_.fit(X_txt,y_trv)
    searches["LR"].best_params_={**searches["LR"].best_params_,"clf__C":best_lr[2]}
    cv_table.loc[cv_table.model=="LR",["cv_macro_f1","cv_std","params"]]=[
        best_lr[0],best_lr[1],str(searches["LR"].best_params_)]
    cv_table=cv_table.sort_values("cv_macro_f1",ascending=False).reset_index(drop=True)

# OOF prediksi untuk statistik berpasangan, kalibrasi, dan inspeksi label.
oof={n:cross_val_predict(rs.best_estimator_,X_txt,y_trv,cv=cv_splits,method="predict")
     for n,rs in searches.items()}
best_classic=cv_table.iloc[0].model
pred_oof=oof[best_classic]
if "SVM" in searches:
    # Nested kalibrasi di setiap fold luar (pipeline menghindari vocabulary leakage).
    base=searches["SVM"].best_estimator_
    cal=CalibratedClassifierCV(base,cv=3)
    P_oof=cross_val_predict(cal,X_txt,y_trv,cv=cv_splits,method="predict_proba",n_jobs=-1)
else: P_oof=None

def ci_macro(p,y,n=2000,seed=SEED):
    rng=np.random.default_rng(seed); vals=[]
    for ix in rng.integers(0,len(y),(n,len(y))):
        vals.append(f1_score(y[ix],p[ix],average="macro",zero_division=0))
    return np.percentile(vals,[2.5,97.5])

# V2 selection: macro-F1 CV tertinggi di antara kandidat klasik; uji test dilakukan sesudahnya.
final=searches[best_classic].best_estimator_
final.fit(X_txt,y_trv)
p_test=final.predict(test.text_tfidf.fillna(""))
test_f1=f1_score(y_test,p_test,average="macro")
test_ci=ci_macro(p_test,y_test)
print("\nV2 terpilih:",best_classic,"| CV macro-F1:",round(float(cv_table.iloc[0].cv_macro_f1),4))
print("V2 test macro-F1:",round(test_f1,4),"| bootstrap 95% CI:",np.round(test_ci,4),"| accuracy:",round(accuracy_score(y_test,p_test),4))
print(classification_report(y_test,p_test,target_names=kelas,digits=3,zero_division=0))
print("Confusion matrix:\n",confusion_matrix(y_test,p_test))

# McNemar pada OOF antara kandidat klasik terbaik dan SVM bila berbeda.
if best_classic != "SVM":
    q=oof["SVM"]
else:
    second=next((n for n in cv_table.model if n != best_classic),None)
    q=oof[second] if second else pred_oof
table=[[int(((pred_oof==y_trv)&(q==y_trv)).sum()),int(((pred_oof==y_trv)&(q!=y_trv)).sum())],
       [int(((pred_oof!=y_trv)&(q==y_trv)).sum()),int(((pred_oof!=y_trv)&(q!=y_trv)).sum())]]
print("OOF McNemar table:",table,"| exact:",mcnemar(table,exact=True))
if P_oof is not None:
    conf=P_oof.max(1); corr=P_oof.argmax(1)==y_trv
    ece=sum(((conf>lo)&(conf<=hi)).mean()*abs(corr[(conf>lo)&(conf<=hi)].mean()-conf[(conf>lo)&(conf<=hi)].mean())
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]) if ((conf>lo)&(conf<=hi)).any())
    print("SVM calibrated OOF | logloss",round(log_loss(y_trv,P_oof),4),"ECE",round(float(ece),4),
          "balanced acc",round(balanced_accuracy_score(y_trv,P_oof.argmax(1)),4),
          "kappa",round(cohen_kappa_score(y_trv,P_oof.argmax(1)),4),"MCC",round(matthews_corrcoef(y_trv,P_oof.argmax(1)),4))

# Candidate label-noise review from low-confidence OOF examples (cleanlab optional).
if P_oof is not None:
    try:
        from cleanlab.filter import find_label_issues
        issue_ix=find_label_issues(labels=y_trv,pred_probs=P_oof,return_indices_ranked_by="self_confidence")
        issue_method="cleanlab"
    except ImportError:
        issue_ix=np.argsort(P_oof[np.arange(len(y_trv)),y_trv])
        issue_method="fallback: confidence OOF terendah (cleanlab tidak terpasang)"
    review=trv.iloc[issue_ix[:40]][["judul","label"]].copy()
    review["prediksi_OOF"]=[kelas[i] for i in P_oof[issue_ix[:40]].argmax(1)]
    print("\nKandidat audit label:",issue_method); print(review.to_string(index=False))

# Stress tests utama v2: title-only, tanpa judul yang mirip, masking lokasi, kapitalisasi.
STOPWORDS=set(("yang dan di ke dari ini itu untuk pada dengan adalah dalam akan juga atau oleh karena sebagai telah sudah saat ada para tersebut kata ujar katanya mengatakan menurut hingga sampai sebuah satu dua serta namun tetapi sedangkan agar supaya jika bila ketika setelah sebelum antara lebih kepada terhadap dapat bisa hal yaitu yakni dia ia mereka kami kita saya anda nya pun lah kah sangat sekitar bagi seperti sejumlah banyak").split())
def clean_title(s):
    import re
    return " ".join(w for w in re.sub(r"[^a-z0-9\s]"," ",str(s).lower()).split() if w not in STOPWORDS)
p_title=final.predict(test.judul.fillna("").map(clean_title))
clean_idx=sim_test<.6
print("\nJudul saja F1:",round(f1_score(y_test,p_title,average="macro"),4),
      "| test tanpa kembaran n:",int(clean_idx.sum()),"F1:",round(f1_score(y_test[clean_idx],p_test[clean_idx],average="macro"),4) if clean_idx.any() else np.nan)
locs=set("aceh sumatera riau kalimantan nepal ntt bandung sukabumi bogor semeru jakarta maluku los angeles".split())
def mask_loc(s):
    import re
    return re.sub(r"\b(?:"+"|".join(map(re.escape,sorted(locs,key=len,reverse=True)))+r")\b","LOK",str(s),flags=re.I)
masked=final.predict(test.text_tfidf.fillna("").map(mask_loc))
upper=final.predict(test.text_tfidf.fillna("").str.upper())
print("Mask lokasi F1:",round(f1_score(y_test,masked,average="macro"),4),
      "| uppercase F1:",round(f1_score(y_test,upper,average="macro"),4))

# Ringkasan v1 vs v2 dan artefak v2 terpisah; test v2 bersifat eksploratif karena test v1 sudah dilihat.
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
with open(ROOT/"hasil/model/cv_v2.csv","w",encoding="utf-8",newline="") as f:
    cv_table.to_csv(f,index=False,lineterminator="\n")
with open(ROOT/"hasil/model/perbandingan_v1_v2.csv","w",encoding="utf-8",newline="") as f:
    comparison.to_csv(f,index=False,lineterminator="\n")
joblib_path=ROOT/"hasil/model/model_v2.joblib"
import joblib
classes=kelas
artifact={"version":"v2","model_name":best_classic,"classes":classes,"model":final,
          "selection":"5-fold StratifiedGroupKFold macro-F1","cv_macro_f1":float(cv_table.iloc[0].cv_macro_f1),
          "test_macro_f1_exploratory":float(test_f1),"test_ci95_exploratory":test_ci.tolist(),
          "note":"Test v1 sudah pernah dilihat; v2 test bersifat eksploratif."}
joblib.dump(artifact,joblib_path,compress=3)
loaded=joblib.load(joblib_path)
assert np.array_equal(loaded["model"].predict(test.text_tfidf.fillna("")),p_test)
print("Artefak v2 tersimpan dan reload identik:",joblib_path)
