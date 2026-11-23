"""Evaluate on TEST buildings (never used in training or tuning): metrics.json, figures, reports/evaluation.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datetime as dt
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from aegis import models
from aegis.config import ARTIFACTS_DIR, DATA_DIR, FIGURES_DIR, LABEL_TR, LABELS, SHADOW_DAYS
from aegis.features import BAND_FLOOR, BAND_K
from aegis.pipeline import AegisModels

METHODS = {"model": "alarm", "rule": "rule_alarm", "rule_persistent": "rule_persistent"}
METHOD_TR = {"model": "Aegis", "rule": "Sabit kural (tek gece >3)", "rule_persistent": "Sabit kural (3 geceden 2'si)"}
BUCKETS = ["5-20", "20-50", "50-200"]
COL = {"model": "#1f77b4", "rule": "#d62728", "rule_persistent": "#ff9f40"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def stats(t: pd.DataFrame) -> dict:
    d = t["delay"].dropna()
    return dict(n_episodes=int(len(t)), median_delay_nights=float(d.median()) if len(d) else None,
                mean_delay_nights=float(d.mean()) if len(d) else None,
                detected_pct=float(100 * t["delay"].notna().mean()) if len(t) else None)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(DATA_DIR / "features" / "train.parquet")
    va = pd.read_parquet(DATA_DIR / "features" / "val.parquet")
    te = pd.read_parquet(DATA_DIR / "features" / "test.parquet")
    m = AegisModels.load()
    b = m.bundle
    out = m.predict(te)
    out["bucket"] = out["true_leak_lph"].map(lambda v: models.leak_bucket(v) if v > 0 else "")

    # ---- detection
    det, tabs = {}, {}
    for name, col in METHODS.items():
        t = models.detection_table(out, col)
        t["bucket"] = t["leak_lph"].map(models.leak_bucket)
        tabs[name] = t
        det[name] = stats(t)
        det[name]["false_alarms_per_building_month"] = float(models.false_alarms_per_building_month(out, col))
        det[name]["false_alarm_episodes"] = int(models.false_alarm_episodes(out, col))
        post = t[t["onset"] >= SHADOW_DAYS]
        det[name]["onset_after_shadow"] = stats(post)
    det["by_label"] = {n: {l: stats(tabs[n][tabs[n]["label"] == l]) for l in LABELS[1:]} for n in METHODS}
    det["by_leak_bucket"] = {n: {k: stats(tabs[n][(tabs[n]["label"] == "leak") & (tabs[n]["bucket"] == k)])
                                 for k in BUCKETS} for n in METHODS}

    lvl = {}
    for n in METHODS:
        t = tabs[n].merge(out[["building_id", "has_pressure"]].drop_duplicates(), on="building_id")
        lvl[n] = {"level1": stats(t[t["has_pressure"] == 0]), "level2": stats(t[t["has_pressure"] == 1]),
                  "level1_small_leak_5_20": stats(t[(t["has_pressure"] == 0) & (t["label"] == "leak") & (t["bucket"] == "5-20")]),
                  "level2_small_leak_5_20": stats(t[(t["has_pressure"] == 1) & (t["label"] == "leak") & (t["bucket"] == "5-20")])}
    det["by_level"] = lvl
    # ---- diagnosis (post-shadow days)
    ps = out[out["day_index"] >= SHADOW_DAYS]
    yt, yp = ps["true_label"], ps["diagnosis"]
    pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=LABELS, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=LABELS)
    diag = dict(macro_f1=float(f1_score(yt, yp, labels=LABELS, average="macro")), accuracy=float(accuracy_score(yt, yp)),
                per_class={l: dict(precision=float(pr[i]), recall=float(rc[i]), f1=float(f1[i]), support=int(sup[i]))
                           for i, l in enumerate(LABELS)},
                confusion_matrix=cm.tolist(), labels=LABELS, n_days=int(len(ps)))
    # fixed-rule "diagnosis" baseline: normal vs not-normal only
    rule_pred = np.where(ps["rule_alarm"], "leak", "normal")
    diag["rule_binary_f1_abnormal_vs_normal"] = float(f1_score(yt != "normal", rule_pred != "normal"))
    diag["model_binary_f1_abnormal_vs_normal"] = float(f1_score(yt != "normal", yp != "normal"))

    # ---- flow on true leak days
    lk = out[out["true_label"] == "leak"].copy()
    lk["err_phys"] = (lk["leak_lph_physics"] - lk["true_leak_lph"]).abs()
    lk["err_model"] = (lk["leak_lph_model"] - lk["true_leak_lph"]).abs()

    def fstats(g):
        return dict(n=int(len(g)), mae_lph_physics=float(g["err_phys"].mean()), mae_lph_model=float(g["err_model"].mean()),
                    mape_pct_model=float(100 * (g["err_model"] / g["true_leak_lph"]).mean()),
                    mape_pct_physics=float(100 * (g["err_phys"] / g["true_leak_lph"]).mean()))
    flow = fstats(lk)
    flow = dict(mae_lph_physics=flow["mae_lph_physics"], mae_lph_model=flow["mae_lph_model"],
                mape_pct_model=flow["mape_pct_model"], mape_pct_physics=flow["mape_pct_physics"], n_days=int(len(lk)),
                by_bucket={k: fstats(lk[lk["bucket"] == k]) for k in BUCKETS},
                level1=fstats(lk[lk["has_pressure"] == 0]), level2=fstats(lk[lk["has_pressure"] == 1]))

    n_b = out["building_id"].nunique()
    metrics = dict(
        generated_at=dt.datetime.now().isoformat(timespec="seconds"),
        data=dict(n_train=int(tr["building_id"].nunique()), n_val=int(va["building_id"].nunique()),
                  n_test=int(n_b), n_days=int(out.groupby("building_id").size().max())),
        detection=det, diagnosis=diag, flow=flow,
        thresholds=dict(**{k: (float(v) if not isinstance(v, int) else v) for k, v in b["params"].items()},
                        night_band=f"median +/- max({BAND_K}*MAD_sigma, {BAND_FLOOR}) on shadow days (first {SHADOW_DAYS})", small_leak_sample_weight=3.0,
                        fixed_rule_night_starts=3, val_tuning=b["tuning"], legit=b["legit"]),
    )
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    # ---- figures
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    tl = [LABEL_TR[l] for l in LABELS]
    ax.set_xticks(range(4), [t.replace(" ", "\n", 1) for t in tl], fontsize=9)
    ax.set_yticks(range(4), tl, fontsize=9)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n%{100 * cmn[i, j]:.0f}", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black", fontsize=9)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    ax.set_title(f"Teşhis karışıklık matrisi (test, gün sayısı={len(ps)})\nmakro-F1 = {diag['macro_f1']:.2f}")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    groups = [("Tümü", None)] + [(f"Kaçak {k} L/sa", k) for k in BUCKETS] + [("Çek valf", "check_valve"), ("Tank arızası", "tank_fault")]
    x = np.arange(len(groups)); w = 0.27
    for ai, (key, ttl) in enumerate([("detected_pct", "Yakalama oranı (%)"), ("median_delay_nights", "Medyan gecikme (gece)")]):
        for k, n in enumerate(METHODS):
            vals = []
            for _, g in groups:
                t = tabs[n]
                if g is None: sel = t
                elif g in BUCKETS: sel = t[(t["label"] == "leak") & (t["bucket"] == g)]
                else: sel = t[t["label"] == g]
                s = stats(sel)[key]
                vals.append(0 if s is None else s)
            axs[ai].bar(x + (k - 1) * w, vals, w, color=COL[n], label=METHOD_TR[n])
        axs[ai].set_xticks(x, [g[0] for g in groups], rotation=20, ha="right", fontsize=9)
        axs[ai].set_title(ttl)
    axs[0].set_ylim(0, 128); axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Arıza tespiti: Aegis ve sabit kural (test binaları; gecikme yalnız yakalananlar için)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "detection_delay_vs_rule.png", dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8), sharex=True, sharey=True)
    for ax, (col, ttl) in zip(axs, [("leak_lph_physics", "Yalnız fizik"), ("leak_lph_model", "Fizik + düzeltme modeli")]):
        for lv, mk, c in [(1, "o", "#1f77b4"), (0, "^", "#ff7f0e")]:
            g = lk[lk["has_pressure"] == lv]
            ax.scatter(g["true_leak_lph"], g[col].clip(lower=0.5), s=10, alpha=.4, marker=mk, color=c,
                       label="Seviye 2 (basınç var)" if lv else "Seviye 1 (yalnız pompa)")
        ax.plot([1, 300], [1, 300], "k--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Gerçek kaçak (L/sa)")
        mae = lk["err_phys" if col == "leak_lph_physics" else "err_model"].mean()
        ax.set_title(f"{ttl}\nMAE = {mae:.1f} L/sa")
    axs[0].set_ylabel("Tahmin (L/sa)"); axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "flow_true_vs_est.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    vals = [det[n]["false_alarms_per_building_month"] for n in METHODS]
    ax.bar([METHOD_TR[n].replace(" (", "\n(") for n in METHODS], vals, color=[COL[n] for n in METHODS])
    for i, v in enumerate(vals): ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("Yanlış alarm / bina-ay"); ax.set_title("Yanlış alarm oranı (test binaları)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "false_alarms_vs_rule.png", dpi=200); plt.close(fig)

    write_report(metrics)
    print(json.dumps({k: metrics[k] for k in ["data", "detection", "diagnosis", "flow"]}, indent=1, default=float)[:6000])


def f(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def write_report(M):
    D, G, F = M["detection"], M["diagnosis"], M["flow"]
    rows = ""
    for n in METHODS:
        s = D[n]
        rows += (f"| {METHOD_TR[n]} | %{f(s['detected_pct'])} | {f(s['median_delay_nights'])} | {f(s['mean_delay_nights'])} | "
                 f"{f(s['false_alarms_per_building_month'], 2)} |\n")
    brows = ""
    for k in BUCKETS:
        brows += f"| Kaçak {k} L/sa | " + " | ".join(
            f"%{f(D['by_leak_bucket'][n][k]['detected_pct'], 0)} / {f(D['by_leak_bucket'][n][k]['median_delay_nights'])}" for n in METHODS) + " |\n"
    for l in LABELS[1:]:
        if l == "leak": continue
        brows += f"| {LABEL_TR[l]} | " + " | ".join(
            f"%{f(D['by_label'][n][l]['detected_pct'], 0)} / {f(D['by_label'][n][l]['median_delay_nights'])}" for n in METHODS) + " |\n"
    crow = ""
    for l in LABELS:
        p = G["per_class"][l]
        crow += f"| {LABEL_TR[l]} | {p['precision']:.2f} | {p['recall']:.2f} | {p['f1']:.2f} | {p['support']} |\n"
    frow = ""
    for k in BUCKETS:
        s = F["by_bucket"][k]
        frow += f"| {k} L/sa | {s['n']} | {s['mae_lph_physics']:.1f} | {s['mae_lph_model']:.1f} | %{s['mape_pct_model']:.0f} |\n"
    for nm, k in (("Seviye 1 (basınç yok)", "level1"), ("Seviye 2 (basınç var)", "level2")):
        s = F[k]
        frow += f"| {nm} | {s['n']} | {s['mae_lph_physics']:.1f} | {s['mae_lph_model']:.1f} | %{s['mape_pct_model']:.0f} |\n"
    T = M["thresholds"]
    after = {n: D[n]["onset_after_shadow"] for n in METHODS}
    txt = f"""# Aegis model değerlendirmesi

Oluşturulma: {M['generated_at']}. Tüm sayılar **hiç eğitimde veya eşik ayarında kullanılmamış {M['data']['n_test']} test binası** üzerindedir
(eğitim {M['data']['n_train']}, doğrulama {M['data']['n_val']} bina; her biri {M['data']['n_days']} gün, bina bazında ayrım).

## Ne yapıldı

- **Simülatör** (gaz yasası tabanlı basınç tankı + pompa) ile sentetik binalar üretildi: normal kullanım, tesisat kaçağı (5-200 L/sa), çek valf arızası, basınç tankı arızası.
- **Özellikler** (`aegis/features.py`): gece 02-05 pompa çalışma sayısı/süresi/düzenliliği, durma sonrası basınç düşüşü (çek valf imzası, doğrusallık), gaz yasasından debi tahmini, gündüz kısa döngü sayısı ve binanın kendi geçmişine göre sapmalar (yalnızca geçmiş günler kullanılır). Modelin gördüğü ön basınç her zaman **nominal** değerdir; gerçek (arızalı) ön basınç gizlidir.
- **Soru 1, normal mi?** Her bina ilk {SHADOW_DAYS} gün "gölge" modunda kendi bandını öğrenir (medyan ± max({BAND_K}·MAD, {BAND_FLOOR:g}) gece çalışma sayısı) ve binaya göre normalleştirilmiş özelliklerde IsolationForest çalışır. IsolationForest yalnızca eğitim binalarının gerçekten normal olan gecelerinde fit edildi (etiketler yalnız bu geceleri seçmek için kullanıldı, algoritma gözetimsizdir).
- **Soru 2, hangi arıza?** LightGBM 4 sınıf (normal, kaçak, çek valf, tank), doğrulama binalarında erken durdurma.
- **Soru 3, kaç L/sa?** Önce fizik (Seviye 2: gaz yasası debisi eksi tipik yasal gece kullanımı; Seviye 1: çalışma sayısı × tank boşalma hacmi / 3 saat), sonra kaçak günlerinde LightGBM düzeltmesi.
- **Alarm mantığı:** son 3 gecenin en az 2'sinde anormal gece ve sınıflandırıcı normal-değil diyorsa alarm; ya da sınıflandırıcı son 3 gecenin en az 2'sinde yüksek güvenle arıza diyorsa alarm; ayrıca tek bir güçlü anormal gecede kaçak olasılığı eşiği aşarsa alarm (eşik {T['single_night_p_leak']}) (baz çizgisi kaçağı "normal" öğrenmişse). Gölge dönemde yalnızca uç durum (pompa gecenin >%{100 * T['extreme_duty']:.0f}'inde çalışıyor) alarm verir.
- **Eşikler** doğrulama binalarında ayarlandı (yanlış alarm ≤ 0,5 / bina-ay koşuluyla gecikmeyi minimize ederek): IsolationForest anormallik kantili {T['if_quantile']}, sınıflandırıcı "normal değil" eşiği {T['cls_not_normal']}, "yüksek güven" eşiği {T['cls_confident']}. Test verisi hiç ayar için kullanılmadı.

## Sonuçlar: Aegis ve sabit kural

Gecikme = arızanın başladığı geceden ilk alarma kadar gece sayısı (1 = arızanın ilk gecesi), yalnızca yakalananlar için. Yanlış alarm = gerçekte normal bir günde başlayan alarm dizileri, bina-ay başına (aynı paydayla üç yöntem için).

| Yöntem | Yakalanan arıza | Medyan gecikme | Ortalama gecikme | Yanlış alarm / bina-ay |
|---|---|---|---|---|
{rows}
**Dürüst özet:** Aegis'in kazancı yanlış alarmdadır (sabit kurala göre kat kat az). Yakalama oranı ve gecikmede ise sabit kuralı geçmiyoruz: tek gece kuralı daha çok arızayı ve daha erken yakalıyor, çünkü simülasyondaki arızaların çoğu gece >3 çalışma üretiyor; bunun bedeli çok sayıda yanlış alarmdır. Adil karşılaştırma için kalıcı kural (3 geceden 2'si) da verilmiştir.

Arıza sayısı: {D['model']['n_episodes']}. Yalnızca gölge dönemden sonra başlayan arızalarda: Aegis %{f(after['model']['detected_pct'])} (medyan {f(after['model']['median_delay_nights'])} gece), tek gece kuralı %{f(after['rule']['detected_pct'])} ({f(after['rule']['median_delay_nights'])}), kalıcı kural %{f(after['rule_persistent']['detected_pct'])} ({f(after['rule_persistent']['median_delay_nights'])}).
Not: İlk {SHADOW_DAYS} günde başlayan veya baştan var olan arızalarda Aegis'in alarmı gölge dönemi bitmeden (uç durum hariç) verilemez; bu gecikmeye dahildir, sabit kuralın böyle bir kısıtı yoktur.

Sensör seviyesine göre yakalama (Seviye 2 = basınç var, Seviye 1 = yalnız pompa): Aegis Seviye 2 %{f(D['by_level']['model']['level2']['detected_pct'],0)}, Seviye 1 %{f(D['by_level']['model']['level1']['detected_pct'],0)}; küçük kaçaklarda (5-20 L/sa) Seviye 2 %{f(D['by_level']['model']['level2_small_leak_5_20']['detected_pct'],0)} (n={D['by_level']['model']['level2_small_leak_5_20']['n_episodes']}), Seviye 1 %{f(D['by_level']['model']['level1_small_leak_5_20']['detected_pct'],0)} (n={D['by_level']['model']['level1_small_leak_5_20']['n_episodes']}).

Kırılım (yakalama oranı / medyan gecikme):

| Grup | Aegis | Sabit kural | Kalıcı kural |
|---|---|---|---|
{brows}
![Gecikme](figures/detection_delay_vs_rule.png)
![Yanlış alarm](figures/false_alarms_vs_rule.png)

### Teşhis (gölge dönem sonrası günler, n={G['n_days']})

Makro-F1 **{G['macro_f1']:.2f}**, doğruluk **{G['accuracy']:.2f}**. Normal-anormal ikili F1: Aegis {G['model_binary_f1_abnormal_vs_normal']:.2f}, sabit kural {G['rule_binary_f1_abnormal_vs_normal']:.2f} (sabit kural arıza türünü ayırt edemez).

| Sınıf | Kesinlik | Duyarlılık | F1 | Gün |
|---|---|---|---|---|
{crow}
![Karışıklık matrisi](figures/confusion_matrix.png)

### Kaçak debisi (gerçek kaçak günleri, n={F['n_days']})

Tüm günlerde MAE: yalnız fizik {F['mae_lph_physics']:.1f} L/sa, düzeltmeli model **{F['mae_lph_model']:.1f} L/sa**; düzeltmeli MAPE %{F['mape_pct_model']:.0f}.

| Grup | Gün | MAE fizik | MAE model | MAPE model |
|---|---|---|---|---|
{frow}
![Debi](figures/flow_true_vs_est.png)

## Sınırlılıklar (dürüst notlar)

- **Veri sentetiktir.** Hem eğitim hem test aynı simülatörden gelir; sonuçlar gerçek binalardaki başarıyı değil, simülatörün varsayımları altındaki başarıyı gösterir. Gerçek tesisatta gürültü, pompa/tank çeşitliliği ve kullanım alışkanlıkları farklı olacaktır.
- Simülatör varsayımları (kaçak profilleri, çek valf geri akışı, tank ön basınç düşüşü dağılımı, gece kullanım olasılığı) gerçek saha ölçümüyle **kalibre edilmedi**. Gerçek bir gece testi (musluklar kapalı, pompa/basınç kaydı) ile kalibrasyon gerekir.
- Test kümesinde arıza oranı gerçek hayattan çok yüksektir; yanlış alarm oranı normal günlere göre doğru ölçülür ama arıza sayıları gerçekçi sıklığı yansıtmaz.
- Baştan var olan arızalarda bina baz çizgisi arızayı "normal" öğrenir; bu durum yalnızca sınıflandırıcı yolu ile yakalanır ve gölge dönemi bitmeden alarm verilmez.
- Küçük kaçaklar (5-20 L/sa) gündüz kullanımından ayırt edilmesi en zor sınıftır; yakalama oranı daha düşüktür (tabloya bakınız).
- Basınç sensörü olmayan (Seviye 1) binalarda debi tahmini yalnızca çalışma sayısına dayanır ve daha belirsizdir.
- Eşikler doğrulama kümesindeki gecikme-yanlış alarm dengesine göre seçildi; gerçek veriyle yeniden ayarlanmalıdır.
"""
    (Path(__file__).resolve().parent.parent / "reports" / "evaluation.md").write_text(txt)


if __name__ == "__main__":
    main()
