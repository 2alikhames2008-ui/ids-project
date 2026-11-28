"""
Try a single network flow: describe its features and the model says whether
it looks like an attack or normal traffic.
"""

import os

import joblib
import pandas as pd
import streamlit as st

import preprocess as pp

ART = "artifacts"


@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ART, "best_model.joblib"))


@st.cache_data
def load_sample():
    return pd.read_csv(os.path.join(ART, "stream_sample.csv"))


def main():
    if not os.path.exists(os.path.join(ART, "best_model.joblib")):
        st.error("مفيش موديل. شغّل الأول:  python train_model.py")
        st.stop()

    model = load_model()
    sample = load_sample()
    benign = sample[sample["actual"] == 0].iloc[0]
    # a clearly detected attack, so the demo shows a real detection
    attack = sample[sample["actual"] == 1].sort_values(
        "attack_probability", ascending=False).iloc[0]

    st.title("جرّب فلو بنفسك")
    st.caption("عدّل خصائص فلو شبكة وشوف الموديل هيقول عليه إيه. "
               "القيم الافتراضية من فلو سليم حقيقي.")

    example = st.radio("اختار مثال جاهز من الـ test set",
                       ["فلو سليم", "فلو هجوم"], horizontal=True)
    row = benign if example == "فلو سليم" else attack

    with st.form("flow"):
        st.markdown("##### خصائص الفلو")
        c1, c2, c3 = st.columns(3)
        protos = ["tcp", "udp", "icmp"]
        protocol = c1.selectbox("البروتوكول (protocol_type)", protos,
                                index=protos.index(row["protocol_type"]))
        service = c2.text_input("الخدمة (service)", value=str(row["service"]),
                                help="مثال: http, ftp, private, domain")
        flags = ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"]
        flag = c3.selectbox("حالة الاتصال (flag)", flags,
                            index=flags.index(row["flag"]) if row["flag"] in flags else 0)

        c4, c5, c6 = st.columns(3)
        src_bytes = c4.number_input("بايتات مرسلة (src_bytes)", 0, 10_000_000,
                                    int(row["src_bytes"]))
        dst_bytes = c5.number_input("بايتات مستلمة (dst_bytes)", 0, 10_000_000,
                                    int(row["dst_bytes"]))
        count = c6.number_input("عدد الاتصالات لنفس الـ host (count)", 0, 10000,
                                int(row["count"]))

        c7, c8, c9 = st.columns(3)
        srv_count = c7.number_input("srv_count", 0, 10000, int(row["srv_count"]))
        serror = c8.slider("نسبة أخطاء SYN (serror_rate)", 0.0, 1.0,
                           float(row["serror_rate"]), 0.01)
        dst_host_count = c9.number_input("dst_host_count", 0, 255,
                                         int(row["dst_host_count"]))

        go = st.form_submit_button("حلّل الفلو", type="primary")

    if go:
        flow = {c: row[c] for c in pp.NUMERIC}
        flow.update({"protocol_type": protocol, "service": service, "flag": flag,
                     "src_bytes": src_bytes, "dst_bytes": dst_bytes, "count": count,
                     "srv_count": srv_count, "serror_rate": serror,
                     "dst_host_count": dst_host_count})

        X = pd.DataFrame([flow])[pp.CATEGORICAL + pp.NUMERIC]
        pred = model.predict(X)[0]
        classes = list(model.classes_)
        p_attack = float(model.predict_proba(X)[0][classes.index(1)]) if 1 in classes else 0.0

        st.markdown("---")
        a, b = st.columns([1, 2])
        a.metric("احتمال إنه هجوم", "%.1f%%" % (p_attack * 100))
        if pred == 1:
            b.error("**الموديل بيقول: هجوم.** الفلو ده شبه الهجمات اللي اتدرب عليها.")
        else:
            b.success("**الموديل بيقول: ترافيك سليم.** مفيش مؤشرات هجوم في الفلو ده.")
        st.progress(min(max(p_attack, 0.0), 1.0))

    st.markdown("---")
    with st.expander("تحليل بالجملة: ارفع ملف CSV فيه فلوهات كتير"):
        st.write("الملف لازم يكون فيه نفس الأعمدة: "
                 + ", ".join(pp.CATEGORICAL + pp.NUMERIC[:5]) + " ...")
        up = st.file_uploader("CSV", type=["csv"])
        if up is not None:
            df = pd.read_csv(up)
            missing = [c for c in pp.CATEGORICAL + pp.NUMERIC if c not in df.columns]
            if missing:
                st.error("ناقص أعمدة: %s" % ", ".join(missing[:8]))
            else:
                preds = model.predict(df[pp.CATEGORICAL + pp.NUMERIC])
                df["prediction"] = ["هجوم" if p == 1 else "سليم" for p in preds]
                st.success("اتحلل %d فلو، منهم %d هجوم" % (len(df), int((preds == 1).sum())))
                st.dataframe(df[["prediction"] + pp.CATEGORICAL + pp.NUMERIC[:4]].head(50),
                             hide_index=True)

    st.caption("الصفحة دي بتستخدم نفس preprocess.py اللي اتدرب عليه الموديل، "
               "فأي فلو جديد بيمر بنفس التنضيف والـ encoding.")


main()
