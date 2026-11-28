"""
Live traffic simulation: the dashboard replays real test flows one batch at a
time and flags the attacks, like a SOC screen.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

ART = "artifacts"


@st.cache_data
def load_stream():
    df = pd.read_csv(os.path.join(ART, "stream_sample.csv"))
    with open(os.path.join(ART, "metrics.json")) as f:
        m = json.load(f)
    return df, m


def draw(ph, df, cursor):
    """Render the dashboard for the first `cursor` flows."""
    seen = df.iloc[:cursor]
    alerts = seen[seen["predicted"] == 1]
    real_attacks = int((seen["actual"] == 1).sum())
    caught = int(((seen["actual"] == 1) & (seen["predicted"] == 1)).sum())
    false_alarms = int(((seen["actual"] == 0) & (seen["predicted"] == 1)).sum())

    c1, c2, c3, c4 = ph["metrics"]
    c1.metric("فلوهات اتحللت", "{:,}".format(len(seen)))
    c2.metric("هجمات اتكشفت", "{:,}".format(len(alerts)))
    c3.metric("نسبة الكشف", ("%.1f%%" % (100 * caught / real_attacks)) if real_attacks else "-")
    c4.metric("إنذارات كاذبة", "{:,}".format(false_alarms))

    # share of attacks in every window of 50 flows
    win = 50
    s = seen.copy()
    s["window"] = np.arange(len(s)) // win
    rate = s.groupby("window")["predicted"].mean() * 100
    chart_df = pd.DataFrame({"نسبة الهجمات %": rate.values},
                            index=["#%d" % (i + 1) for i in rate.index])
    ph["chart"].line_chart(chart_df, height=260)

    if len(alerts):
        show = alerts.tail(12).iloc[::-1].copy()
        show["الاحتمال %"] = (show["attack_probability"] * 100).round(1)
        show["الحقيقة"] = np.where(show["actual"] == 1, "هجوم", "سليم")
        cols = ["service", "protocol_type", "src_bytes", "dst_bytes",
                "dst_host_count", "الاحتمال %", "الحقيقة"]
        ph["table"].dataframe(
            show[cols].rename(columns={
                "service": "الخدمة", "protocol_type": "البروتوكول",
                "src_bytes": "بايتات مرسلة", "dst_bytes": "بايتات مستلمة",
                "dst_host_count": "عدد الاتصالات"}),
            hide_index=True)
    else:
        ph["table"].info("مفيش هجمات في الفلوهات دي لحد دلوقتي.")

    ph["progress"].progress(min(cursor / len(df), 1.0),
                            text="اتحلل %d من %d فلو" % (cursor, len(df)))


def main():
    if not os.path.exists(os.path.join(ART, "stream_sample.csv")):
        st.error("مفيش داتا. شغّل الأول:  python train_model.py")
        st.stop()

    df, metrics = load_stream()

    st.title("محاكاة ترافيك مباشر")
    st.caption(
        "اللوحة بتعيد تشغيل %d فلو حقيقي من الـ test set كأنهم ترافيك داخل على الشبكة، "
        "والموديل (%s) بيحكم على كل واحد." % (len(df), metrics["best_model"])
    )

    if "cursor" not in st.session_state:
        st.session_state.cursor = min(400, len(df))

    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    step = b1.button("+ 100 فلو", type="secondary")
    auto = b2.button("تشغيل تلقائي", type="primary")
    reset = b3.button("من الأول")

    if reset:
        st.session_state.cursor = 0
        st.rerun()
    if step:
        st.session_state.cursor = min(st.session_state.cursor + 100, len(df))

    ph = {"metrics": [c.empty() for c in st.columns(4)]}
    st.markdown("#### نسبة الهجمات على مدى البث")
    ph["chart"] = st.empty()
    st.markdown("#### آخر الإنذارات")
    ph["table"] = st.empty()
    ph["progress"] = st.empty()

    draw(ph, df, st.session_state.cursor)

    if auto:
        bar = st.progress(0.0, text="جاري البث...")
        for i in range(20):
            if st.session_state.cursor >= len(df):
                break
            st.session_state.cursor = min(st.session_state.cursor + 50, len(df))
            draw(ph, df, st.session_state.cursor)
            pct = (i + 1) / 20
            bar.progress(pct, text="جاري البث... %d فلو" % st.session_state.cursor)
            time.sleep(0.35)
        bar.empty()

    st.markdown("---")
    st.caption(
        "ملحوظة: دي محاكاة من الـ test set. التشغيل على شبكة لايف محتاج التقاط الباكتات "
        "بـ scapy أو CICFlowMeter وتحويلها لنفس الـ 41 feature."
    )


main()


