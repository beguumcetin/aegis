"""Aegis panel entry point.  Run:  .venv/bin/streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Aegis", page_icon=":material/water_drop:", layout="wide",
                   initial_sidebar_state="collapsed")

_mode = "light" if st.get_option("theme.base") == "light" else "dark"
_static = Path(__file__).resolve().parent / "static"
st.logo(str(_static / f"aegis_logo_{_mode}.svg"), size="large", icon_image=str(_static / f"aegis_icon_{_mode}.svg"))

nav = st.navigation([
    st.Page("views/panel.py", title="Kontrol merkezi", icon=":material/water_drop:", default=True),
    st.Page("views/canli_senaryo.py", title="Canlı senaryo", icon=":material/play_circle:", url_path="canli"),
    st.Page("views/model_basarisi.py", title="Model başarısı", icon=":material/insights:", url_path="model"),
], position="top")
nav.run()
