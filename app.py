"""
Network Intrusion Detection Dashboard
=====================================
Entry point: builds the navigation and the shared style, then runs the chosen
page. Start it with:

    streamlit run app.py

Pages:
    pages/overview.py        key numbers, model comparison, confusion matrix
    pages/live_simulation.py replays test flows like a live SOC feed
    pages/try_a_flow.py      score one flow you describe yourself
"""

import streamlit as st

st.set_page_config(
    page_title="كشف التسلل بالتعلم الآلي",
    page_icon=":material/shield:",
    layout="wide",
)

# Arabic interface: text runs right-to-left, but code blocks, tables and
# charts stay left-to-right so numbers and English names keep their order.
st.markdown(
    """
    <style>
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], .stSelectbox, .stNumberInput, .stSlider
    { direction: rtl; text-align: right; }
    [data-testid="stMarkdownContainer"] pre,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stDataFrame"] { direction: ltr; text-align: left; }
    h1, h2, h3, h4 { text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("pages/overview.py", title="نظرة عامة", icon=":material/dashboard:", default=True),
    st.Page("pages/live_simulation.py", title="محاكاة مباشرة", icon=":material/sensors:"),
    st.Page("pages/try_a_flow.py", title="جرّب فلو", icon=":material/science:"),
]

st.navigation(pages).run()


