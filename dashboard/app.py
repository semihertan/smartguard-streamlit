"""Streamlit dashboard for the deployed SmartGuard model."""

from base64 import b64encode
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

# Streamlit Cloud adds the entrypoint directory to the import path.
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dashboard.backend import load_predictor, load_release
from dashboard.live import show_live


STYLE = Path(__file__).with_name("theme.css")
ICON = Path(__file__).with_name("smartguard-icon.png")
st.set_page_config(page_title="SmartGuard | IoT Güvenlik Paneli", page_icon=str(ICON), layout="wide")

PAGE_ICONS = {
    "Canlı ağ": "hub",
    "Test sonuçları": "monitoring",
    "Seçilen özellikler": "bar_chart",
}
DATASET_URL = "https://archive.ics.uci.edu/dataset/442/detection%2Bof%2Biot%2Bbotnet%2Battacks%2Bn%2Bbaiot"


@st.cache_resource
def cached_predictor(serving):
    return load_predictor(serving)


def pct(value):
    return "%" + f"{value * 100:.4f}".replace(".", ",")


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def show_chart(chart):
    st.altair_chart(
        chart.configure(
            background="transparent",
            view=alt.ViewConfig(strokeWidth=0),
            axis=alt.AxisConfig(labelColor="#afbedb", titleColor="#eff3ff",
                                gridColor="#2c3b5e", domainColor="#526483", tickColor="#526483"),
        ),
        width="stretch", theme=None,
    )


def confusion_chart(record):
    classes = ["Normal", "Zararlı"]
    cells = []
    for real, names in zip(classes, (("tn", "fp"), ("fn", "tp")), strict=True):
        total = sum(record[key] for key in names)
        for label, key in zip(classes, names, strict=True):
            count = record[key]
            cells.append({"Gerçek": real, "Tahmin": label, "Kayıt": integer(count), "Pay": count / total})
    base = alt.Chart(pd.DataFrame(cells)).encode(
        x=alt.X("Tahmin:N", sort=classes, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Gerçek:N", sort=classes, axis=alt.Axis(labelAngle=0)),
        tooltip=[alt.Tooltip("Gerçek:N"), alt.Tooltip("Tahmin:N"), alt.Tooltip("Kayıt:N"),
                 alt.Tooltip("Pay:Q", title="Gerçek sınıf içindeki pay", format=".3%")],
    )
    squares = base.mark_rect(stroke="#152039", strokeWidth=3).encode(
        color=alt.Color("Pay:Q", scale=alt.Scale(domain=[0, 1], range=["#253354", "#5068ba"]), legend=None),
    )
    text = base.mark_text(fontWeight=700, fontSize=17, color="#eff3ff").encode(text="Kayıt:N")
    return (squares + text).properties(height=220)


def show_results(release):
    legacy = release["serving"]["model"] == "XGBoost"
    if legacy:
        record = release["e1_test"]
        st.caption(f"E1 · Bilinen cihazlar · {integer(record['rows'])} eşleşmesiz test kaydı")
    else:
        record = release["known_test"]
        mode = st.radio("Değerlendirme", ("E2 · Görülmemiş cihazlar", "Panel · Bilinen cihazlar"),
                        horizontal=True, key="evaluation_mode")
        if mode.startswith("E2"):
            record = release["lodo"]
            st.caption(f"LODO · {integer(record['rows'])} eşleşmesiz kayıt · Dokuz modelin cihaz ortalaması. "
                       "Matris ve hata sayıları dokuz turun toplamıdır.")
        else:
            st.caption(f"Dağıtılan tek model · {integer(record['rows'])} eşleşmesiz kayıt · Dokuz bilinen cihaz")
        st.caption("Panel modelini bağımsız bir yeni cihazda henüz sınamadık.")
    metrics = (
        ("Dengeli doğruluk", pct(record["balanced_accuracy"])),
        ("Saldırı yakalama", pct(record["recall"])),
        ("Yanlış alarm oranı", pct(record["false_positive_rate"])),
        ("F1", pct(record["f1"])),
    )
    for column, (label, value) in zip(st.container(key="results_metrics").columns(4), metrics, strict=True):
        column.metric(label, value)

    left, right = st.container(key="report_charts").columns(2, border=True)
    with left:
        st.subheader("Karışıklık matrisi")
        show_chart(confusion_chart(record))
    with right:
        st.subheader("Hata sayıları")
        st.metric("Yanlış alarm", integer(record["fp"]))
        st.metric("Kaçan saldırı", integer(record["fn"]))
    if record is release.get("lodo"):
        st.caption("Samsung’da tek zararlı kayıt kaldı. Bu cihazın duyarlılığı tek tahmine bağlı.")
        with st.expander("Cihaz bazlı sonuçlar"):
            rows = [{"Cihaz": r["device"], "Kayıt": r["rows"], "Zararlı": r["malicious"],
                     "Dengeli doğruluk": pct(r["balanced_accuracy"]), "F1": pct(r["f1"]),
                     "Yanlış alarm": r["fp"], "Kaçan": r["fn"]} for r in release["devices"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("Diğer ölçümler"):
        labels = {"accuracy": "Accuracy", "precision": "Precision", "roc_auc": "ROC-AUC",
                  "pr_auc": "PR-AUC", "average_precision": "Average Precision"}
        labels["specificity"] = "Özgüllük"
        rows = [{"Ölçüm": label, "Değer": pct(record[key])} for key, label in labels.items()
                if record.get(key) is not None]
        if "log_loss" in record:
            rows.append({"Ölçüm": "Log Loss", "Değer": f"{record['log_loss']:.6f}".replace(".", ",")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_features(serving, model):
    if serving["model"] == "Random Forest":
        st.caption("Eğitimde Pearson |r| ≥ 0,95 olan özellikleri önem sırasına göre eledik. "
                   "Grafik son modeldeki ortalama Gini safsızlığı azalmasını gösterir.")
        st.caption(f"Alarm eşiği {serving['threshold']:.8f} · Risk skoru, ağaçların zararlı sınıf skorlarının ortalamasıdır.")
        importance = model.feature_importances_
    else:
        st.caption("Alternatif E1 modeli · Toplam kazanç payı")
        gain = model.get_score(importance_type="total_gain")
        total = sum(gain.values())
        importance = [gain.get(f"f{i}", 0) / total if total else 0 for i in range(len(serving["features"]))]
    values = pd.DataFrame({"Özellik": serving["features"], "Önem": importance})
    values = values.nlargest(20, "Önem")
    chart = alt.Chart(values).mark_bar(color="#9bafff", cornerRadiusEnd=4, size=16).encode(
        x=alt.X("Önem:Q", title="Ağaç içi önem payı", axis=alt.Axis(format=".0%")),
        y=alt.Y("Özellik:N", title=None, sort="-x", axis=alt.Axis(labelLimit=225)),
        tooltip=[alt.Tooltip("Özellik:N"), alt.Tooltip("Önem:Q", format=".3%")],
    ).properties(height=max(280, 23 * len(values)))
    with st.container(border=True, key="selected_feature_chart"):
        st.subheader("Model içi önem · ilk 20 özellik")
        show_chart(chart)
    with st.expander("Modelin girdi sırası"):
        st.dataframe(pd.DataFrame({"Sıra": range(1, len(importance) + 1),
                                   "Özellik": serving["features"], "Önem": importance}),
                     hide_index=True, width="stretch")


def main():
    st.html(STYLE)
    with st.container(key="top_navigation"):
        brand, navigation, source = st.columns((1, 2, 1), vertical_alignment="center", gap="small")
        icon = b64encode(ICON.read_bytes()).decode("ascii")
        brand.html(f'''<div class="sg-brand">
          <img class="sg-mark" src="data:image/png;base64,{icon}" alt="" width="36" height="36">
          <strong>SmartGuard</strong>
        </div>''')
        page = navigation.radio("Gezinme", tuple(PAGE_ICONS), horizontal=True, label_visibility="collapsed",
                                key="top_navigation_items", width="stretch",
                                format_func=lambda item: f":material/{PAGE_ICONS[item]}: {item}")
        source.link_button("N‑BaIoT", DATASET_URL, icon=":material/arrow_outward:", type="tertiary",
                           key="dataset_source", help="UCI Machine Learning Repository veri seti")
    try:
        release = load_release()
        serving = release["serving"]
        model = cached_predictor(serving)
        if page == "Canlı ağ":
            show_live(release, model)
            return
        feature_count = len(serving["features"])
        with st.container(key="report_page"):
            st.html(f'<header class="sg-page-header"><h1>{page}</h1><p>{serving["model"]} · {feature_count} özellik</p></header>')
            if page == "Test sonuçları":
                show_results(release)
            else:
                show_features(serving, model)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Panel verileri yüklenemedi. {error}")


if __name__ == "__main__":
    main()
