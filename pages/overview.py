"""
Overview page: the numbers, the comparison between models and the charts.
"""

import json
import os

import joblib
import pandas as pd
import streamlit as st

ART = "artifacts"
FIG = "figures"


@st.cache_data
def load_metrics():
    with open(os.path.join(ART, "metrics.json")) as f:
        return json.load(f)


def main():
    if not os.path.exists(os.path.join(ART, "metrics.json")):
        st.error("مفيش موديل متدرب. شغّل الأول:  python train_model.py")
        st.stop()

    metrics = load_metrics()
    best = metrics["best_model"]
    res = metrics["results"][best]
    data = metrics["data"]

    st.title("نظام كشف التسلل بالتعلم الآلي")
    st.caption(
        "داتا سيت NSL-KDD  •  اتدرب في %s  •  على %s فلو شبكة"
        % (metrics["trained_at"], "{:,}".format(metrics["train_rows_used"]))
    )

    # ---------------------------------------------------------- key numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الدقة (Accuracy)", "%.2f%%" % (res["accuracy"] * 100))
    c2.metric("الـ F1", "%.2f%%" % (res["f1"] * 100))
    c3.metric("إنذارات كاذبة", "%.2f%%" % (res["false_alarm_rate"] * 100),
              help="ترافيك سليم اتصنف غلط إنه هجوم")
    c4.metric("هجمات عدّت", "%.2f%%" % (res["missed_attack_rate"] * 100),
              help="هجمات الموديل ما شفهاش")

    st.markdown("---")

    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("مقارنة الموديلات")
        rows = []
        for name, r in metrics["results"].items():
            rows.append({
                "الموديل": name,
                "Accuracy": round(r["accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1": round(r["f1"], 4),
                "وقت التدريب (ث)": r["train_seconds"],
            })
        table = pd.DataFrame(rows).sort_values("F1", ascending=False)
        st.dataframe(table, hide_index=True)
        st.success("الموديل الأفضل: %s بدقة %.2f%%" % (best, res["accuracy"] * 100))
        if os.path.exists(os.path.join(FIG, "model_comparison.png")):
            st.image(os.path.join(FIG, "model_comparison.png"),
                     caption="مقارنة الدقة والـ F1 بين الموديلات التلاتة")

    with right:
        st.subheader("مصفوفة الالتباس (Confusion Matrix)")
        if os.path.exists(os.path.join(FIG, "confusion_matrix.png")):
            st.image(os.path.join(FIG, "confusion_matrix.png"),
                     caption="الصف = الحقيقة، العمود = توقع الموديل")

    st.markdown("---")
    left2, right2 = st.columns([1, 1.1])

    with left2:
        st.subheader("أهم الـ features")
        if os.path.exists(os.path.join(FIG, "feature_importance.png")):
            st.image(os.path.join(FIG, "feature_importance.png"),
                     caption="أهم 15 feature حسب موديل %s"
                             % (metrics.get("importance_model") or best))

    with right2:
        st.subheader("الداتا بعد التنضيف")
        st.markdown(
            """
- **Train:** {train:,} فلو (الخام {train_raw:,})
- **Test:** {test:,} فلو (الخام {test_raw:,})
- **صفوف مكررة اتشالت:** {dup:,}
- **قيم ناقصة:** {miss:,}
- **نسبة الهجمات في التدريب:** {atk:.1f}%
- **عدد الـ features بعد الـ encoding:** {feat}
            """.format(
                train=data["train_rows_clean"], train_raw=data["train_rows_raw"],
                test=data["test_rows_clean"], test_raw=data["test_rows_raw"],
                dup=data["train_duplicates_removed"] + data["test_duplicates_removed"],
                miss=data["missing_values"], atk=data["train_attack_ratio"] * 100,
                feat=metrics["n_features_after_encoding"],
            )
        )
        st.info(
            "الدقة حوالي 80% على الـ test الرسمي مش ضعف: مجموعة الاختبار فيها أنواع هجوم "
            "الموديل ما شفهاش في التدريب. لو قسمنا الداتا عشوائي هتطلع 99%، بس الرقم ده "
            "مضلل والرقم الرسمي هو اللي يتكتب في البحث."
        )

    st.markdown("---")
    st.subheader("إزاي تقرأ الأرقام دي")
    st.markdown(
        """
- **Accuracy**: نسبة التوقعات الصح من الإجمالي. لوحدها مش كفاية لما الداتا غير متوازنة.
- **Precision**: من كل اللي الموديل قال عليه هجوم، كام واحد فعلاً هجوم.
- **Recall**: من كل الهجمات الحقيقية، الموديل لقط كام منها. ده الأهم في الأمن.
- **F1**: متوسط بين Precision و Recall.
- **False alarm rate**: ترافيك سليم بيتصنف هجوم، وبيملّي المحلل بإنذارات كاذبة.
- **Missed attacks**: هجمات عدّت من غير ما تبان، ودي أخطر حاجة.
        """
    )
    st.caption("من القائمة على الشمال: محاكاة مباشرة، أو جرّب فلو بنفسك.")


main()


