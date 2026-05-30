import streamlit.web.cli as stcli
import sys
import os

sys.argv = [
    "streamlit",
    "run",
    "app/frontend.py",
    "--server.port=8501",
    "--server.address=0.0.0.0"
]

sys.exit(stcli.main())