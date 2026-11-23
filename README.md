# Aegis

Apartman hidroforlarının gece verisinden gizli su kaçağını ve pompa arızalarını bulan sistem. Yeni sayaç gerektirmez;
hidroforun zaten ürettiği pompa çalış/dur kayıtlarını ve (varsa) basınç sensörünü kullanır.

![Kontrol merkezi](reports/screens/koyu/1_kontrol_merkezi.png)

## Fikir

Bina, bodrumdaki pompa ve basınç tankından beslenir. Gece 02:00–05:00 arası neredeyse kimse su kullanmaz; pompa ya hiç
ya bir kez kalkar. Tesisatta kaçak varsa basınç düzenli bir hızla düşer ve pompa saat gibi aralıklarla kalkar.
Tankın gaz yasası (P·V sabit, mutlak basınçla) bu kalkışları litreye çevirir:

- 100 L tank, 3,0 / 4,5 bar → her kalkışta ~26 L
- Gece 3 saatte 5 kalkış → ~43 L/saat kaçak → ayda ~31 m³

Sistem dört soruyu yanıtlar: **bu gece normal mi → değilse sebebi ne → kaçaksa ne kadar → yönetici ne yapmalı.**

## Nasıl çalışır

| Adım | Yöntem |
|---|---|
| Veri | Pompa çalış/dur olayları + 1 Hz basınç (Seviye 2) ya da yalnız çalış/dur (Seviye 1) |
| Gösterge | Her gün için 40 gösterge: gece kalkış sayısı, aralıkların düzenliliği, basınç düşüş hızı ve doğrusallığı, gündüz kısa çalışmalar, binanın kendi geçmişine göre sapmalar |
| Normal mi? | İlk 14 gün gölge mod: her bina kendi normal bandını öğrenir; üstüne Isolation Forest |
| Neden? | LightGBM, 4 sınıf: normal, kaçak, çek valf arızası, basınç tankı arızası |
| Ne kadar? | Gaz yasasından fizik tahmini + LightGBM düzeltmesi → L/saat, m³/ay, ₺/ay |
| Uyarı | Tek tuhaf gece yetmez: son 3 gecenin 2'sinde sapma ve teşhis, ya da çok güçlü tek gece |

Veri, fizik tabanlı bir simülatörden gelir (`aegis/simulator.py`): saniye adımlı pompa + basınç tankı, daire başına
olay tabanlı su kullanımı, kaçak / çek valf / tank arızası senaryoları ve yanlış alarm tuzağı olarak alışılmadık
gece kullanımları. Eğitim, eşik ayarı ve test binaları birbirinden ayrıdır.

## Sonuçlar (120 test binası × 60 gece, sentetik veri)

| | Aegis | Sabit kural (gece > 3 kalkış) |
|---|---|---|
| Yakalanan arıza | %93,5 | %94,8 |
| Medyan tespit süresi | 2 gece | 1 gece |
| Yanlış alarm / bina / ay | **0,20** | 2,64 |
| Sebep teşhisi (macro-F1) | 0,83 | – |
| Kaçak debisi hatası (MAE) | 14 L/saat | – |

Sabit kural bir gece daha erken öter ama yaklaşık 13 kat fazla yanlış alarm verir ve sebebini söyleyemez.
Zayıf noktalar: 5–20 L/saat küçük kaçaklarda yakalama %69; çek valf arızalarında isabet %57. Sonuçlar simülatörün
varsayımlarına bağlıdır; gerçek binada kalibrasyon gerekir. Ayrıntılar: [`reports/evaluation.md`](reports/evaluation.md).

## Panel

Streamlit, üç ekran: **Kontrol merkezi** (bina listesi, uyarı kartı, gece ritmi, basınç eğrisi, 2.5D tesisat şeması,
harita), **Canlı senaryo** (simülatörde arıza başlat, model gece gece izlesin) ve **Model başarısı**.

| Canlı senaryo | Model başarısı |
|---|---|
| ![](reports/screens/koyu/2_canli_senaryo.png) | ![](reports/screens/koyu/3_model_basarisi.png) |

## Çalıştırma

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/streamlit_app.py        # panel (örnek veri ve eğitilmiş model depoda)
```

Açık tema için: `--theme.base light --theme.primaryColor "#0A7BD3" --theme.backgroundColor "#F2F6FA" --theme.secondaryBackgroundColor "#FFFFFF" --theme.textColor "#0E2236"`

Veriyi ve modelleri baştan üretmek için:

```bash
.venv/bin/python scripts/generate_dataset.py   # sentetik binalar → data/features/
.venv/bin/python scripts/train.py              # modeller → artifacts/
.venv/bin/python scripts/evaluate.py           # metrikler ve şekiller → artifacts/metrics.json, reports/
.venv/bin/python scripts/build_demo_data.py    # panelin örnek binaları → data/demo/
.venv/bin/python -m pytest -q
```

## Klasörler

```
aegis/     simulator, features, models, pipeline, physics, explain (Türkçe uyarı metinleri)
app/       Streamlit paneli (views/, ui.py, twin.py)
scripts/   veri üretimi, eğitim, değerlendirme
artifacts/ eğitilmiş modeller ve metrikler
data/demo/ panelin örnek binaları
reports/   değerlendirme raporu, şekiller, ekran görüntüleri
tests/
```
