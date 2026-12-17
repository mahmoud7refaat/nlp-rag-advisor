"""Entry point: streamlit run app.py

All interface code lives in src/ui.py so the layout stays importable and
testable; this file only starts it.
"""

from src.ui import main

main()
