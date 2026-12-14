# SmartGuard yerel dağıtımı

## Başlatma

Windows’ta arşivi bir klasöre aç ve PowerShell’i o klasörde başlat. Python 3.12 ve pip ile aşağıdaki komutları çalıştır.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Mevcut proje ortamında doğrudan son komutu kullan. Panel [127.0.0.1:8501](http://127.0.0.1:8501) adresinde açılır. Uygulama, model dosyaları ve gerekli deney tabloları pakette yer alır. Tahmin ve rapor görünümleri bu dosyalardan çalışır.

Üst çubukta Canlı ağ, Test sonuçları ve Seçilen özellikler sekmeleri bulunur. Panel varsayılan olarak 20 özellikli Random Forest kullanır.

## Canlı ağ demosu

Panel, tam sayfa **Ağ Merkezi** ile açılır. **Simülasyonu başlat** düğmesi kayıtlı ev ağı trafiğini oynatır. Ağ geçidine doğru hareket eden ışıklar sağlıklı bağlantılarda mavi, modelin alarm verdiği bağlantılarda kırmızıdır. Duraklatınca ışıklar yerinde durur, devam edince aynı konumdan hareket eder. Topolojideki cihaza tıklayarak ayrıntılarını açabilirsin. Cihaz ayrıntıları, aktif alarmlar ve son olaylar geniş ekranda topolojinin sağında, dar ekranda altında yer alır.

Paket, N‑BaIoT E1 test bölümünden 300 özellik vektörü içerir. Panel her turda dokuz cihaz için 115 sütundan seçilen 20 sütunu eğitim sırasına koyarak puanlar. Cihazın durumu modelin karar eşiğine göre güncellenir. Ağ adresleri demoya aittir ve trafik veri setinden oynatılır.


## Dağıtılan model

E2 iç doğrulamasında özellik sayısını ve ağaç ayarlarını belirledik. Dokuz cihazın eğitim bölümleriyle yeniden sıralama yapıp tek bir Random Forest eğittik. Panel, ağaçların zararlı sınıf skorlarının ortalaması 0,6385740982570101 veya üstündeyse alarm verir. Bu skorun gerçek saldırı olasılığına kalibre edildiği varsayılmamalıdır. Dosya ve özellik sırası [dağıtım kaydında](model_selection.json) bulunur. Yalnızca güvenilir yerel model dosyalarını kullanın.

Test sonuçlarında E2, dokuz ayrı eğitimden elde edilen cihaz ortalamalarını gösterir. Panel seçeneği, dağıtılan tek modelin dokuz bilinen cihazdaki eşleşmesiz testidir. Bağımsız onuncu cihazda ölçüm yoktur. Seçilen özellikler sekmesinde önem payları ve girdi sırası yer alır.

Oynatma verisi değiştirilmedi. Beşinci turda Ecobee için Mirai alarmı ve SimpleHome 1002 için bir yanlış alarm görülür. Durumlar kayıt etiketinden bağımsız olarak modelin kararına göre değişir.

## Alternatif model

Eski XGBoost’u açmak için Streamlit’i durdurup aynı PowerShell penceresinde çalıştırın.

```powershell
$env:SMARTGUARD_MODEL = "xgboost"
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Random Forest’a dönmek için aynı değişkeni `"rf"` yapıp paneli yeniden başlatın. Girdi CSV’sinde yalnızca seçili sütunların tamamı veya 115 sütunluk tam şema kabul edilir. Sütunlar başlık adına göre sıralanır.
