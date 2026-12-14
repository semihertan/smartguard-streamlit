"""Load SmartGuard's deployed model and score its feature CSVs."""

import csv
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import Booster


ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS = 50_000
MAX_MB = 64
ARTIFACTS = {
    "Random Forest": "models/rf_lodo/deployment/random_forest.joblib",
    "XGBoost": "models/regularization/E1_anova/115/xgboost.ubj",
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_release(alternative=None):
    if alternative is None:
        alternative = os.getenv("SMARTGUARD_MODEL", "rf").lower()
    if alternative not in ("rf", "xgboost"):
        raise ValueError("SMARTGUARD_MODEL için rf veya xgboost seçin.")
    path = ROOT / "deployment" / ("xgboost_alternative.json" if alternative == "xgboost" else "model_selection.json")
    release = json.loads(path.read_text(encoding="utf-8"))
    serving = release["serving"]
    full = release["input_features"]
    columns = serving["features"]
    expected = "XGBoost" if alternative == "xgboost" else "Random Forest"
    legacy = expected == "XGBoost"
    if (release["format_version"] != (3 if legacy else 4)
            or serving["model"] != expected or serving["model_file"] != ARTIFACTS[expected]
            or serving["experiment"] != ("E1" if legacy else "E2-guided")
            or len(full) != 115 or len(set(full)) != 115
            or len(columns) != (115 if legacy else 20)
            or columns != [name for name in full if name in set(columns)]
            or not 0 <= serving["threshold"] <= 1):
        raise ValueError("Dağıtım kaydı model şemasıyla eşleşmiyor.")
    if not legacy:
        report = release["lodo"]
        if report["size"] != len(columns) or report["folds"] != 9:
            raise ValueError("E2 raporu kayıtlı özellik sayısıyla uyumsuz.")
    return release


def load_predictor(serving):
    name = serving["model"]
    if name not in ARTIFACTS or serving["model_file"] != ARTIFACTS[name]:
        raise ValueError("Bilinmeyen model dosyası.")
    path = ROOT / ARTIFACTS[name]
    if sha256(path) != serving["model_sha256"]:
        raise ValueError("Model sağlama toplamı doğrulanamadı.")
    if name == "Random Forest":
        model = joblib.load(path)
        if (not isinstance(model, RandomForestClassifier)
                or list(model.smartguard_features_) != serving["features"]
                or model.n_features_in_ != len(serving["features"])
                or model.classes_.tolist() != [0, 1]
                or model.get_params() != dict(serving["parameters"], n_jobs=1)):
            raise ValueError("Random Forest yapılandırması veya sütun sırası geçersiz.")
    else:
        model = Booster(params={"nthread": 1}, model_file=path)
        if model.num_features() != len(serving["features"]):
            raise ValueError("XGBoost şeması geçersiz.")
    return model


def parse_features(payload, columns, full_columns, max_rows=MAX_ROWS):
    if len(payload) > MAX_MB * 1024**2:
        raise ValueError(f"CSV dosyası {MAX_MB} MB sınırını aşıyor.")
    try:
        reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        headers = set(header)
        if len(headers) != len(header):
            raise ValueError("CSV başlığında yinelenen sütun adları var.")
        if headers not in (set(columns), set(full_columns)):
            missing = [name for name in columns if name not in headers]
            extras = [name for name in header if name not in full_columns]
            message = [f"CSV, {len(columns)} seçilmiş sütunu veya {len(full_columns)} sütunlu tam şemayı içermeli."]
            if missing:
                message.append(f"Eksik ({len(missing)}) " + ", ".join(missing[:3]))
            if extras:
                message.append(f"Tanımsız ({len(extras)}) " + ", ".join(name[:60] for name in extras[:3]))
            raise ValueError(" ".join(message))
        indices = [header.index(name) for name in columns]
        blocks, pending = [], []
        for i, row in enumerate(reader, start=1):
            if i > max_rows:
                raise ValueError(f"CSV en fazla {max_rows:,} kayıt içerebilir.".replace(",", "."))
            if len(row) != len(header):
                raise ValueError(f"{reader.line_num}. satırda sütun sayısı hatalı.")
            try:
                values = [float(value) for value in row]
            except ValueError as error:
                raise ValueError(f"{reader.line_num}. satırda boş veya sayısal olmayan değer var.") from error
            pending.append(values)
            if len(pending) == 4096:
                blocks.append(np.asarray(pending))
                pending = []
        if pending:
            blocks.append(np.asarray(pending))
    except UnicodeDecodeError as error:
        raise ValueError("CSV dosyasını UTF-8 olarak kaydedin.") from error
    except csv.Error as error:
        raise ValueError("CSV biçimi geçersiz. Ayırıcı olarak virgül kullanın.") from error
    if not blocks:
        raise ValueError("CSV başlığından sonra en az bir veri satırı gerekli.")
    matrix = np.concatenate(blocks)
    bad = np.flatnonzero(~np.isfinite(matrix).all(axis=1))
    if bad.size:
        raise ValueError(f"{bad[0] + 1}. kayıtta sonlu olmayan değer var.")
    return matrix if header == columns else matrix[:, indices]


def score_matrix(data, model, threshold):
    data = np.asarray(data)
    forest = isinstance(model, RandomForestClassifier)
    width = model.n_features_in_ if forest else model.num_features()
    if data.ndim != 2 or not len(data) or data.shape[1] != width:
        raise ValueError(f"Model {width} sütunlu bir girdi bekliyor.")
    if not np.isfinite(data).all() or np.max(np.abs(data)) > np.finfo(np.float32).max:
        raise ValueError("Geçersiz veya float32 aralığını aşan değer.")
    if not 0 <= threshold <= 1:
        raise ValueError("Geçersiz alarm eşiği.")
    matrix = np.ascontiguousarray(data, dtype=np.float32)
    scores = model.predict_proba(matrix)[:, 1] if forest else model.inplace_predict(matrix)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Model geçersiz bir risk skoru üretti.")
    return scores, np.asarray(scores >= threshold, dtype=np.uint8)


def score_csv(payload, model, release):
    serving = release["serving"]
    matrix = parse_features(payload, serving["features"], release["input_features"])
    scores, labels = score_matrix(matrix, model, serving["threshold"])
    return pd.DataFrame({
        "kayit": np.arange(1, len(labels) + 1),
        "tahmin": labels,
        "sinif": np.where(labels == 1, "Zararlı", "Normal"),
        "zararli_skoru": scores,
    })
