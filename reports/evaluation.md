# Aegis model değerlendirmesi

Oluşturulma: 2026-11-23T18:59:29. Tüm sayılar **hiç eğitimde veya eşik ayarında kullanılmamış 120 test binası** üzerindedir
(eğitim 300, doğrulama 60 bina; her biri 60 gün, bina bazında ayrım).

## Ne yapıldı

- **Simülatör** (gaz yasası tabanlı basınç tankı + pompa) ile sentetik binalar üretildi: normal kullanım, tesisat kaçağı (5-200 L/sa), çek valf arızası, basınç tankı arızası.
- **Özellikler** (`aegis/features.py`): gece 02-05 pompa çalışma sayısı/süresi/düzenliliği, durma sonrası basınç düşüşü (çek valf imzası, doğrusallık), gaz yasasından debi tahmini, gündüz kısa döngü sayısı ve binanın kendi geçmişine göre sapmalar (yalnızca geçmiş günler kullanılır). Modelin gördüğü ön basınç her zaman **nominal** değerdir; gerçek (arızalı) ön basınç gizlidir.
- **Soru 1, normal mi?** Her bina ilk 14 gün "gölge" modunda kendi bandını öğrenir (medyan ± max(2.5·MAD, 1) gece çalışma sayısı) ve binaya göre normalleştirilmiş özelliklerde IsolationForest çalışır. IsolationForest yalnızca eğitim binalarının gerçekten normal olan gecelerinde fit edildi (etiketler yalnız bu geceleri seçmek için kullanıldı, algoritma gözetimsizdir).
- **Soru 2, hangi arıza?** LightGBM 4 sınıf (normal, kaçak, çek valf, tank), doğrulama binalarında erken durdurma.
- **Soru 3, kaç L/sa?** Önce fizik (Seviye 2: gaz yasası debisi eksi tipik yasal gece kullanımı; Seviye 1: çalışma sayısı × tank boşalma hacmi / 3 saat), sonra kaçak günlerinde LightGBM düzeltmesi.
- **Alarm mantığı:** son 3 gecenin en az 2'sinde anormal gece ve sınıflandırıcı normal-değil diyorsa alarm; ya da sınıflandırıcı son 3 gecenin en az 2'sinde yüksek güvenle arıza diyorsa alarm; ayrıca tek bir güçlü anormal gecede kaçak olasılığı eşiği aşarsa alarm (eşik 0.9) (baz çizgisi kaçağı "normal" öğrenmişse). Gölge dönemde yalnızca uç durum (pompa gecenin >%50'inde çalışıyor) alarm verir.
- **Eşikler** doğrulama binalarında ayarlandı (yanlış alarm ≤ 0,5 / bina-ay koşuluyla gecikmeyi minimize ederek): IsolationForest anormallik kantili 0.75, sınıflandırıcı "normal değil" eşiği 0.2, "yüksek güven" eşiği 0.3. Test verisi hiç ayar için kullanılmadı.

## Sonuçlar: Aegis ve sabit kural

Gecikme = arızanın başladığı geceden ilk alarma kadar gece sayısı (1 = arızanın ilk gecesi), yalnızca yakalananlar için. Yanlış alarm = gerçekte normal bir günde başlayan alarm dizileri, bina-ay başına (aynı paydayla üç yöntem için).

| Yöntem | Yakalanan arıza | Medyan gecikme | Ortalama gecikme | Yanlış alarm / bina-ay |
|---|---|---|---|---|
| Aegis | %93.5 | 2.0 | 5.5 | 0.20 |
| Sabit kural (tek gece >3) | %94.8 | 1.0 | 1.9 | 2.64 |
| Sabit kural (3 geceden 2'si) | %88.3 | 1.0 | 2.6 | 0.97 |

**Dürüst özet:** Aegis'in kazancı yanlış alarmdadır (sabit kurala göre kat kat az). Yakalama oranı ve gecikmede ise sabit kuralı geçmiyoruz: tek gece kuralı daha çok arızayı ve daha erken yakalıyor, çünkü simülasyondaki arızaların çoğu gece >3 çalışma üretiyor; bunun bedeli çok sayıda yanlış alarmdır. Adil karşılaştırma için kalıcı kural (3 geceden 2'si) da verilmiştir.

Arıza sayısı: 77. Yalnızca gölge dönemden sonra başlayan arızalarda: Aegis %93.7 (medyan 2.0 gece), tek gece kuralı %95.2 (1.0), kalıcı kural %87.3 (1.0).
Not: İlk 14 günde başlayan veya baştan var olan arızalarda Aegis'in alarmı gölge dönemi bitmeden (uç durum hariç) verilemez; bu gecikmeye dahildir, sabit kuralın böyle bir kısıtı yoktur.

Sensör seviyesine göre yakalama (Seviye 2 = basınç var, Seviye 1 = yalnız pompa): Aegis Seviye 2 %93, Seviye 1 %95; küçük kaçaklarda (5-20 L/sa) Seviye 2 %67 (n=9), Seviye 1 %75 (n=4).

Kırılım (yakalama oranı / medyan gecikme):

| Grup | Aegis | Sabit kural | Kalıcı kural |
|---|---|---|---|
| Kaçak 5-20 L/sa | %69 / 13.0 | %85 / 1.0 | %77 / 1.0 |
| Kaçak 20-50 L/sa | %100 / 2.0 | %100 / 1.0 | %100 / 2.0 |
| Kaçak 50-200 L/sa | %100 / 1.0 | %100 / 1.0 | %100 / 1.0 |
| Çek valf arızası | %93 / 2.0 | %93 / 1.0 | %93 / 1.0 |
| Basınç tankı arızası | %100 / 3.0 | %94 / 3.0 | %72 / 2.0 |

![Gecikme](figures/detection_delay_vs_rule.png)
![Yanlış alarm](figures/false_alarms_vs_rule.png)

### Teşhis (gölge dönem sonrası günler, n=5520)

Makro-F1 **0.83**, doğruluk **0.87**. Normal-anormal ikili F1: Aegis 0.84, sabit kural 0.66 (sabit kural arıza türünü ayırt edemez).

| Sınıf | Kesinlik | Duyarlılık | F1 | Gün |
|---|---|---|---|---|
| Normal kullanım | 0.85 | 0.97 | 0.91 | 3267 |
| Tesisat kaçağı | 0.87 | 0.72 | 0.79 | 1366 |
| Çek valf arızası | 0.94 | 0.57 | 0.71 | 383 |
| Basınç tankı arızası | 0.99 | 0.88 | 0.93 | 504 |

![Karışıklık matrisi](figures/confusion_matrix.png)

### Kaçak debisi (gerçek kaçak günleri, n=1492)

Tüm günlerde MAE: yalnız fizik 17.9 L/sa, düzeltmeli model **14.0 L/sa**; düzeltmeli MAPE %49.

| Grup | Gün | MAE fizik | MAE model | MAPE model |
|---|---|---|---|---|
| 5-20 L/sa | 419 | 10.1 | 8.1 | %110 |
| 20-50 L/sa | 434 | 16.6 | 15.0 | %43 |
| 50-200 L/sa | 639 | 24.0 | 17.2 | %14 |
| Seviye 1 (basınç yok) | 474 | 14.8 | 12.8 | %37 |
| Seviye 2 (basınç var) | 1018 | 19.4 | 14.6 | %55 |

![Debi](figures/flow_true_vs_est.png)

## Sınırlılıklar (dürüst notlar)

- **Veri sentetiktir.** Hem eğitim hem test aynı simülatörden gelir; sonuçlar gerçek binalardaki başarıyı değil, simülatörün varsayımları altındaki başarıyı gösterir. Gerçek tesisatta gürültü, pompa/tank çeşitliliği ve kullanım alışkanlıkları farklı olacaktır.
- Simülatör varsayımları (kaçak profilleri, çek valf geri akışı, tank ön basınç düşüşü dağılımı, gece kullanım olasılığı) gerçek saha ölçümüyle **kalibre edilmedi**. Gerçek bir gece testi (musluklar kapalı, pompa/basınç kaydı) ile kalibrasyon gerekir.
- Test kümesinde arıza oranı gerçek hayattan çok yüksektir; yanlış alarm oranı normal günlere göre doğru ölçülür ama arıza sayıları gerçekçi sıklığı yansıtmaz.
- Baştan var olan arızalarda bina baz çizgisi arızayı "normal" öğrenir; bu durum yalnızca sınıflandırıcı yolu ile yakalanır ve gölge dönemi bitmeden alarm verilmez.
- Küçük kaçaklar (5-20 L/sa) gündüz kullanımından ayırt edilmesi en zor sınıftır; yakalama oranı daha düşüktür (tabloya bakınız).
- Basınç sensörü olmayan (Seviye 1) binalarda debi tahmini yalnızca çalışma sayısına dayanır ve daha belirsizdir.
- Eşikler doğrulama kümesindeki gecikme-yanlış alarm dengesine göre seçildi; gerçek veriyle yeniden ayarlanmalıdır.
