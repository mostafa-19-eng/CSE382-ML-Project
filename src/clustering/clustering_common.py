"""Shared preprocessing, sampling, and evaluation for Phase 2."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.preprocessing import encode_month  # Bet7awel el month le sin w cos 3ashan December w January yeb2o 2orayebeen.

DATA = Path("data/H2_cleaned_deduplicated.csv")  # El data el clean w deduplicated: 52,145 booking.
RESULTS = Path("outputs/clustering/phase2")  # Hena el CSV results w el graphs.
ARTIFACTS = Path("artifacts/clustering")  # Hena el models el fitted w el preprocessing artifacts.
SEED = 42  # 3ashan na5od nafs el random sample kol mara.
THREADS = 2  # Ben7aded el threads 3ashan el CPU usage yeb2a controlled.
SAMPLE_SIZE = 6_000  # Agglomerative beyfit 6000 row; el metric samples 3000 + 3000.
MAX_NOISE_PCT = 30  # DBSCAN bas: law el noise aktar men 30% nerfod el trial.
MIN_CLUSTER_PCT = 1  # Agglomerative: kol cluster lazem yeb2a 1% 3ala el a2al (60 row).
MAX_LARGEST_CLUSTER_PCT = 95  # Agglomerative: akbar cluster mayzeedsh 3an 95% (5700 row).
TITLES = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}

LOG_FEATURES = ["LeadTime", "StaysInWeekNights", "PreviousCancellations",  # Features feha skewness, fa ben3mel log1p abl el scaling.
                "PreviousBookingsNotCanceled"]
SCALED_FEATURES = ["StaysInWeekendNights", "TotalGuests"]  # Numerical features han3melaha scaling 3alatool men 8er log.
CATEGORIES = ["Meal", "MarketSegment", "DistributionChannel", "CustomerType"]  # Categories malhash tarteeb ra2my, fa one-hot encoding.
MONTH = "ArrivalDateMonth"  # El shohor dawraya, mesh 1 le 12 3ady.
REPEAT = "IsRepeatedGuest"  # Aslan 0 aw 1, mesh me7tag encoding.
FEATURES = LOG_FEATURES + SCALED_FEATURES + CATEGORIES + [MONTH, REPEAT]  # 12 raw features; ADR w IsCanceled excluded 3ashan el clusters matet2assarsh bel targets.

# load_data: preprocessing shared lel 3 algorithms; kaman collect() fel clustering_phase2.py.
def load_data():
    bookings = pd.read_csv(DATA, usecols=FEATURES)  # Ben2ra el 12 feature bas men el data, mesh kol el columns.
    for column in CATEGORIES + [MONTH]:
        bookings[column] = bookings[column].str.strip().replace("", np.nan)  # Benms7 el spaces w n7awel el empty strings le missing values.
    preprocessor = ColumnTransformer([  # Kol group men el features leh preprocessing mo5talef.
        ("log_scale", make_pipeline(SimpleImputer(strategy="median"),  # El median by3awad el missing values w mayet2assarsh bel outliers awy.
                                    FunctionTransformer(np.log1p), StandardScaler()), LOG_FEATURES),  # log1p yeshta8al ma3 el zero w by2alel el skew; ba3dein scaling 3ashan el distances.
        ("scale", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), SCALED_FEATURES),  # Median imputation, ba3dein scaling: mean=0 w variance=1.
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent"),  # El mode: ne3awad el missing category bel category el akter tekraran.
            OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False),  # El rare categories a2al men 1% tetgam3; unknown categories zeros; output dense array.
        ), CATEGORIES),
        ("month", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                FunctionTransformer(encode_month)), [MONTH]),  # Ben7awel el month le sin w cos 3ashan January yeb2a 2areeb men December.
        ("repeat", SimpleImputer(strategy="most_frequent"), [REPEAT]),  # El repeated guest aslan binary, fa imputation bas.
    ])
    return bookings, preprocessor.fit_transform(bookings[FEATURES]), preprocessor  # Fit yet3alem el preprocessing men el full data; transform ye3mel matrix 52145 x 27.

# metric_samples: nafs el tuning/reporting samples lel fair comparison; collect() byesta5demha kaman.
def metric_samples(bookings):
    sample = bookings.sample(n=SAMPLE_SIZE, random_state=SEED).index.to_numpy()  # 6000 row IDs random men 8er repetition, nafs seed fa nafs el rows.
    return np.split(sample, 2)  # Nos el sample tuning w el nos el tany reporting; mafish overlap benhom.

# evaluate: bet7seb Silhouette w Davies-Bouldin 3ala el rows elly score_fit() beyeb3athom.
def evaluate(features, labels):
    """Score the supplied rows, excluding DBSCAN's noise label."""
    keep = labels != -1  # El -1 noise fel DBSCAN; el mask byesheelhom men el metrics.
    cluster_count = len(np.unique(labels[keep]))  # 3adad el clusters el mawgooda fel rows elly hanscore.
    scores = {
        "evaluation_rows": len(labels),
        "scored_rows": int(keep.sum()),
        "scored_clusters": cluster_count,
        "silhouette": None,  # None ma3naha el metric mesh valid law el shoroot mat7a2e2tsh.
        "davies_bouldin": None,
    }
    if 2 <= cluster_count < scores["scored_rows"]:  # El metrics me7taga 2 clusters 3ala el a2al w a2al men 3adad el points.
        scores["silhouette"] = float(silhouette_score(features[keep], labels[keep]))  # Silhouette: cohesion w separation; el a3la a7san.
        scores["davies_bouldin"] = float(davies_bouldin_score(features[keep], labels[keep]))  # Davies-Bouldin: scatter / separation; el a2al a7san.
    return scores

# prepare_data: el 6 model files betnadeeha; sample_fit=True lel Agglomerative bas.
def prepare_data(*, sample_fit=False):
    bookings, features, _ = load_data()  # El _ ma3naha mesh me7tageen el fitted preprocessor hena.
    tune_ids, report_ids = metric_samples(bookings)  # Nafs el 3000 tuning w el 3000 reporting lel kol.
    if sample_fit:  # True fel Agglomerative 3ashan el full fit te2eel O(n^2) memory.
        fit_ids = np.concatenate([tune_ids, report_ids])  # El 6000 fitted rows homa el tuning wel reporting ma3 ba3d.
        # The two metric samples occupy consecutive positions inside this fitted subset.
        tune_at = np.arange(len(tune_ids))  # Local positions 0..2999 fel matrix el sampled, mesh original CSV IDs.
        report_at = np.arange(len(tune_ids), len(fit_ids))  # Local positions 3000..5999 lel reporting.
        return features[fit_ids], fit_ids, tune_at, report_at  # Agglomerative: matrix 6000 row + original IDs + local metric positions.
    return features, bookings.index.to_numpy(), tune_ids, report_ids  # KMeans/DBSCAN: full 52145 row; el metric rows part men el fit, mesh unseen test.

# score_fit: ba3d kol model.fit() fel baseline wel tuning, betgama3 el metrics w el cluster sizes.
def score_fit(model, params, train, evaluate_at, fit_time):
    labels = model.labels_  # labels_ feha cluster ID lel kol row ba3d model.fit().
    cluster_sizes = {
        int(label): int(count)
        for label, count in zip(*np.unique(labels, return_counts=True)) if label != -1  # np.unique betgeb el label w 3adado; zip yegama3hom fel dictionary men 8er noise.
    }
    sizes = sorted(cluster_sizes.values(), reverse=True)  # Beyratab el cluster sizes men el akbar lel as8ar.
    noise = int(np.count_nonzero(labels == -1))  # Ben3ed el -1 labels (noise); fel KMeans w Agglomerative da zero.
    return {
        "params": params,
        "train_rows": len(train),
        "fit_time_s": fit_time,
        "n_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "noise_count": noise,
        "noise_pct": 100 * noise / len(train),
        "second_cluster_pct": 100 * sizes[1] / len(train) if len(sizes) >= 2 else 0.0,  # Nesbet tany akbar cluster men kol fitted rows law fe 2 clusters 3ala el a2al.
        **evaluate(train[evaluate_at], labels[evaluate_at]),  # evaluate 3al tuning rows fel trials aw reporting rows fel final fit; ** bedmag el scores.
    }

# eligible: fel tuning files bas, benfilter el configurations abl ma ne5tar el best.
def eligible(algorithm, scores):
    if scores["silhouette"] is None:  # Law el metric mesh valid, el configuration yetrafad.
        return False
    if algorithm == "kmeans":  # KMeans: ay trial 3ando silhouette valid ye5osh el selection.
        return True
    if algorithm == "dbscan":  # DBSCAN: el noise lazem mayzeedsh 3an 30%.
        return scores["noise_pct"] <= MAX_NOISE_PCT
    shares = [100 * size / scores["train_rows"] for size in scores["cluster_sizes"].values()]  # El ba2y Agglomerative: ne7seb nesbet kol cluster men el 6000 fitted rows.
    return (
        min(shares) >= MIN_CLUSTER_PCT and max(shares) <= MAX_LARGEST_CLUSTER_PCT  # Kol cluster >= 1% w akbar cluster <= 95%.
        and scores["scored_clusters"] == len(shares)  # Lazem kol el fitted clusters teb2a mawgooda fel tuning sample.
    )

# score_dbscan_report: DBSCAN baseline wel final optimized bas, metrics 3al sample + full-data DB.
def score_dbscan_report(model, params, train, evaluate_at, fit_time):
    scores = score_fit(model, params, train, evaluate_at, fit_time)  # Na5od el normal sample metrics el awal.
    non_noise = model.labels_ != -1  # Mask lel full fitted data men 8er DBSCAN noise.
    labels = model.labels_[non_noise]
    scores["full_scored_rows"] = int(non_noise.sum())  # 3adad el rows elly mesh noise fel full dataset.
    scores["davies_bouldin_full"] = (
        float(davies_bouldin_score(train[non_noise], labels))  # Full-data DB index; mesh full-data Silhouette 3ashan el pairwise cost.
        if 2 <= scores["n_clusters"] < len(labels) else None
    )
    return scores

# save_run: kol el model files betnadeeha fel a5er; joblib elly collect() beyload meno.
def save_run(algorithm, variant, model, fit_ids, scores, trials=None):
    key = f"{algorithm}_{variant}"  # Esmo masalan kmeans_baseline aw agglomerative_optimized.
    result = {"algorithm": algorithm, "variant": variant, **scores}  # **scores bedmag el dictionary beta3 el metrics.
    ARTIFACTS.mkdir(parents=True, exist_ok=True)  # Ye3mel el folder law mesh mawgood; exist_ok may5aleesh fe error law mawgood.
    joblib.dump({"model": model, "fit_ids": fit_ids, "result": result, "trials": trials or []},  # Ben7faz el fitted model w row IDs w results w kol tuning trials.
                ARTIFACTS / f"{key}.joblib")  # Momken nload el artifact tany fel clustering_phase2.py --collect men 8er fit.
    print(f"{DATA}: {len(fit_ids):,} fitted rows. {key} {scores['params']}: "
          f"{scores['n_clusters']} clusters, {scores['noise_count']} noise, "
          f"Silhouette {scores['silhouette']}, Davies-Bouldin {scores['davies_bouldin']}, "
          f"{scores['fit_time_s']:.3f}s fit.", flush=True)  # Fit time bel seconds; flush 3ashan el output yezhar 3alatool.
