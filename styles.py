"""
styles.py
---------
Centralized Light and Dark theme tokens and CSS for Wellness Ledger.
"""

import streamlit as st

PALETTES = {
    "Light": {
        "scheme": "light",
        "bg": "#FAF8FF",
        "card": "#FFFFFF",
        "cover_bg": "#EEE7FA",
        "focus_bg": "#F2ECFF",
        "soft": "#E9E0FF",
        "ink": "#333044",
        "muted": "#6F6880",
        "line": "#E4DDF2",
        "input_border": "#D2C6E8",
        "accent": "#7558B7",
        "hover_bg": "#E9E0FF",
        "good": "#4E7A64",
        "risk": "#B85C64",
        "shadow": "0 2px 10px rgba(51, 48, 68, 0.04)",
    },
    "Dark": {
        "scheme": "dark",
        "bg": "#171522",
        "card": "#211E2D",
        "cover_bg": "#211E2D",
        "focus_bg": "#302743",
        "soft": "#302743",
        "ink": "#F2EEF9",
        "muted": "#B8B0C9",
        "line": "#3B354B",
        "input_border": "#564A6E",
        "accent": "#B9A0F0",
        "hover_bg": "#3A2E50",
        "good": "#5D9478",
        "risk": "#D4737B",
        "shadow": "none",
    },
}


def get_tokens(appearance: str = "Light") -> dict:
    return PALETTES.get(appearance, PALETTES["Light"])


def inject_styles(appearance: str = "Light") -> dict:
    t = get_tokens(appearance)
    primary_btn_bg = "#7558B7"

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

    :root {{
      color-scheme: {t['scheme']};
      --bg: {t['bg']};
      --card: {t['card']};
      --ink: {t['ink']};
      --muted: {t['muted']};
      --line: {t['line']};
      --accent: {t['accent']};
      --soft: {t['soft']};
    }}

    html, body, [class*="css"] {{
      font-family: 'DM Sans', sans-serif !important;
      color: {t['ink']} !important;
      font-size: 16px !important;
    }}

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {{
      background: {t['bg']} !important;
      color: {t['ink']} !important;
    }}

    #MainMenu, footer, [data-testid="stElementToolbar"] {{
      display: none !important;
      visibility: hidden !important;
    }}
    header[data-testid="stHeader"] {{
      background: transparent !important;
      height: 0 !important;
    }}

    .block-container {{
      max-width: 1040px !important;
      padding: 1.25rem 1.5rem 3.5rem !important;
      margin: 0 auto !important;
    }}

    /* Full-width flush container alignment */
    div[data-testid="stElementContainer"],
    div[data-testid="stMarkdownContainer"] {{
      width: 100% !important;
      max-width: 100% !important;
      margin-left: 0 !important;
      margin-right: 0 !important;
    }}

    /* Generous vertical & horizontal breathing room */
    div[data-testid="stVerticalBlock"] {{
      gap: 0.9rem !important;
    }}
    div[data-testid="stHorizontalBlock"] {{
      gap: 1.15rem !important;
      align-items: stretch !important;
      margin-top: 0.25rem !important;
      margin-bottom: 0.35rem !important;
    }}

    /* Typography */
    .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4, label, legend,
    [data-testid="stWidgetLabel"] * {{
      color: {t['ink']} !important;
      opacity: 1 !important;
    }}
    .stCaption, [data-testid="stCaptionContainer"] * {{
      color: {t['muted']} !important;
      opacity: 1 !important;
    }}

    /* Tooltip '?' icon styled to match the header text color */
    div[data-testid="stTooltipIcon"],
    div[data-testid="stTooltipIcon"] button,
    [data-testid="stWidgetLabel"] svg {{
      color: {t['ink']} !important;
      opacity: 0.9 !important;
    }}
    div[data-testid="stTooltipIcon"] svg,
    [data-testid="stWidgetLabel"] svg path,
    [data-testid="stWidgetLabel"] svg circle {{
      stroke: {t['ink']} !important;
      color: {t['ink']} !important;
    }}
    div[data-testid="stTooltipIcon"]:hover {{
      opacity: 1 !important;
    }}

    /* Topbar */
    .ledger-topbar {{
      display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid {t['line']};
      padding: 0 0 0.75rem 0;
      margin-bottom: 0.25rem;
    }}
    .ledger-topbar .brand {{
      font-family: 'DM Serif Display', serif !important;
      font-size: 1.75rem !important;
      color: {t['ink']} !important;
      letter-spacing: -0.02em;
    }}

    /* Headings & Kickers */
    .ledger-section {{
      color: {t['ink']} !important;
      font-family: 'DM Serif Display', serif !important;
      font-size: 1.45rem !important;
      margin: 1.25rem 0 0.45rem 0 !important;
    }}
    .page-heading {{ margin: 0.65rem 0 0.85rem !important; }}
    .page-heading h1 {{
      color: {t['ink']} !important;
      font-family: 'DM Serif Display', serif !important;
      font-size: 2.05rem !important;
      font-weight: 400 !important;
      margin: 0 !important;
    }}
    .page-heading p {{ color: {t['muted']} !important; font-size: 0.86rem !important; margin: 0.25rem 0 0 !important; }}
    .dashboard-kicker {{
      color: {t['muted']} !important; text-transform: uppercase; letter-spacing: 0.09em;
      font-size: 0.65rem !important; font-weight: 700;
    }}

    /* Cards */
    .ledger-dashboard-score, .ledger-dashboard-empty, .ledger-dashboard-focus,
    .ledger-goal-card, .history-row, .empty-card, .factor-card, .score-trend-card,
    .ledger-factor-row, .checkin-group-title, div[data-testid="stMetric"] {{
      background: {t['card']} !important;
      border: 1px solid {t['line']} !important;
      border-radius: 12px !important;
      box-shadow: {t['shadow']} !important;
      width: 100% !important;
      box-sizing: border-box !important;
    }}
    .ledger-dashboard-score {{ padding: 1.15rem 1.2rem !important; }}
    .ledger-dashboard-empty {{ padding: 1.25rem !important; }}
    .ledger-dashboard-focus {{
      background: {t['focus_bg']} !important;
      border-left: 3px solid {t['accent']} !important;
      padding: 0.85rem 0.95rem !important;
    }}

    /* Check-in Group Banners — clean separation above & below */
    .checkin-group-title {{
      display: flex !important;
      align-items: center !important;
      justify-content: flex-start !important;
      gap: 0.75rem !important;
      margin: 1.65rem 0 0.95rem 0 !important;
      padding: 0.85rem 1.1rem !important;
      font-family: 'DM Serif Display', serif !important;
      font-size: 1.15rem !important;
    }}
    .checkin-group-title small {{
      font-family: 'DM Sans', sans-serif !important;
      color: {t['muted']} !important;
      font-size: 0.78rem !important;
      font-weight: 400 !important;
    }}

    /* Score & Factors */
    .score-layout {{ display: flex; align-items: center; justify-content: space-between; gap: 1.25rem; }}
    .score-big, .ledger-score-number {{
      font-family: 'DM Serif Display', serif !important;
      font-size: 3.4rem !important; line-height: 1 !important; color: {t['ink']} !important;
    }}
    .score-band, .ledger-score-band {{ color: {t['accent']} !important; font-weight: 700 !important; }}
    .score-caption {{ color: {t['muted']} !important; font-size: 0.75rem !important; margin-top: 0.3rem; }}
    .ledger-factor-row {{
      display: flex; align-items: center; justify-content: space-between; gap: 1rem;
      padding: 0.7rem 0.95rem !important;
    }}
    .ledger-factor-label {{ color: {t['ink']} !important; font-weight: 700 !important; }}
    .ledger-factor-value {{ color: {t['ink']} !important; font-weight: 600 !important; }}
    .ledger-factor-points {{ color: {t['muted']} !important; font-size: 0.78rem !important; margin-left: 0.35rem; }}
    .ledger-factor-advice {{ color: {t['muted']} !important; font-size: 0.82rem !important; line-height: 1.5; padding: 0.25rem 0.95rem 0.55rem; }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.4rem; }}
    .factor-card {{ padding: 0.9rem !important; min-height: 100px; }}
    .factor-title {{ font-weight: 700; font-size: 0.82rem; color: {t['ink']} !important; }}
    .factor-status {{ color: {t['accent']} !important; font-size: 0.68rem; font-weight: 700; margin-top: 0.18rem; }}
    .factor-copy {{ color: {t['muted']} !important; font-size: 0.74rem; line-height: 1.45; margin-top: 0.4rem; }}

    /* Metrics */
    div[data-testid="stMetric"] {{ padding: 0.85rem 0.95rem !important; min-height: 74px !important; }}
    div[data-testid="stMetricLabel"] * {{ color: {t['muted']} !important; font-size: 0.72rem !important; font-weight: 600 !important; }}
    div[data-testid="stMetricValue"] * {{ color: {t['ink']} !important; font-size: 1.45rem !important; }}

    /* Space between label / '?' tooltip icon and the input box below it */
    div[data-testid="stNumberInput"] > label,
    div[data-testid="stTextInput"] > label,
    div[data-testid="stSelectbox"] > label,
    div[data-testid="stDateInput"] > label,
    div[data-testid="stWidgetLabel"] {{
      margin-bottom: 0.45rem !important;
      padding-bottom: 0.1rem !important;
    }}

    /* Hide Streamlit's "Press Enter to apply" helper bar */
    div[data-testid="InputInstructions"] {{
      display: none !important;
      height: 0 !important;
      margin: 0 !important;
      padding: 0 !important;
    }}

    /* Clean Unified Input Container */
    div[data-testid="stNumberInputContainer"],
    div[data-testid="stTextInput"] [data-baseweb="input"],
    div[data-testid="stDateInput"] [data-baseweb="input"],
    div[data-testid="stSelectbox"] [data-baseweb="select"],
    div[data-testid="stMultiSelect"] [data-baseweb="select"] {{
      display: flex !important;
      align-items: center !important;
      width: 100% !important;
      background: {t['card']} !important;
      background-color: {t['card']} !important;
      border: 1px solid {t['input_border']} !important;
      border-radius: 10px !important;
      min-height: 2.65rem !important;
      box-shadow: none !important;
      overflow: hidden !important;
      box-sizing: border-box !important;
    }}

    /* Force dark/light card background onto all nested BaseWeb input & selectbox divs */
    div[data-testid="stTextInput"] [data-baseweb="input"] > div,
    div[data-testid="stTextInput"] [data-baseweb="base-input"],
    div[data-testid="stTextInput"] [data-baseweb="base-input"] > div,
    div[data-testid="stDateInput"] [data-baseweb="input"] > div,
    div[data-testid="stDateInput"] [data-baseweb="base-input"],
    div[data-testid="stDateInput"] [data-baseweb="base-input"] > div,
    div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
    div[data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    div[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] [data-baseweb="select"] > div > div {{
      background: {t['card']} !important;
      background-color: {t['card']} !important;
      border: 0 !important;
      box-shadow: none !important;
      outline: none !important;
    }}

    div[data-testid="stNumberInputContainer"]:focus-within,
    div[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
    div[data-testid="stDateInput"] [data-baseweb="input"]:focus-within,
    div[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
    div[data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within {{
      border-color: {t['accent']} !important;
      box-shadow: 0 0 0 2px {t['soft']} !important;
    }}

    /* Strip inner border around text field inside stNumberInput */
    div[data-testid="stNumberInput"] [data-baseweb="input"],
    div[data-testid="stNumberInput"] [data-baseweb="base-input"],
    div[data-testid="stNumberInputContainer"] > div:first-child {{
      border: 0 !important;
      border-radius: 0 !important;
      background: transparent !important;
      box-shadow: none !important;
      flex: 1 1 auto !important;
      width: 100% !important;
    }}

    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input,
    div[data-testid="stDateInput"] input {{
      background: transparent !important;
      color: {t['ink']} !important;
      -webkit-text-fill-color: {t['ink']} !important;
      caret-color: {t['ink']} !important;
      border: 0 !important;
      padding: 0.5rem 0.85rem !important;
      font-size: 0.9rem !important;
      width: 100% !important;
    }}

    /* Remove '-' and '+' stepper buttons completely */
    div[data-testid="stNumberInput"] button,
    div[data-testid="stNumberInputContainer"] button,
    div[data-testid="stNumberInputStepDown"],
    div[data-testid="stNumberInputStepUp"] {{
      display: none !important;
      visibility: hidden !important;
      width: 0 !important;
      height: 0 !important;
      padding: 0 !important;
      margin: 0 !important;
    }}

    div[data-testid="stTextInput"] input::placeholder {{
      color: {t['muted']} !important;
      -webkit-text-fill-color: {t['muted']} !important;
      opacity: 0.75 !important;
    }}
    div[data-testid="stTextInput"] input:-webkit-autofill {{
      -webkit-text-fill-color: {t['ink']} !important;
      box-shadow: 0 0 0 1000px {t['card']} inset !important;
    }}
    div[data-testid="stSelectbox"] [data-baseweb="select"] *,
    div[data-testid="stSelectbox"] [data-baseweb="select"] input,
    div[data-testid="stMultiSelect"] [data-baseweb="select"] * {{
      color: {t['ink']} !important;
      -webkit-text-fill-color: {t['ink']} !important;
      background: transparent !important;
    }}
    div[data-testid="stSelectbox"] [data-baseweb="select"] svg,
    div[data-testid="stMultiSelect"] [data-baseweb="select"] svg {{
      fill: {t['ink']} !important;
      color: {t['ink']} !important;
    }}
    [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{
      background: {t['card']} !important;
      border: 1px solid {t['line']} !important;
    }}
    [role="option"], [role="option"] * {{
      background: {t['card']} !important;
      color: {t['ink']} !important;
      -webkit-text-fill-color: {t['ink']} !important;
    }}
    [role="option"][aria-selected="true"], [role="option"]:hover,
    [role="option"][aria-selected="true"] *, [role="option"]:hover * {{
      background: {t['hover_bg']} !important;
      color: {t['ink']} !important;
    }}

    /* Checkboxes */
    [data-testid="stCheckbox"] label span[role="checkbox"],
    [data-testid="stCheckbox"] label > span:first-child {{
      border: 1.5px solid {t['accent']} !important;
      background-color: {t['card']} !important;
      border-radius: 5px !important;
    }}
    [data-testid="stCheckbox"] label span[role="checkbox"][aria-checked="true"],
    [data-testid="stCheckbox"] input:checked + span,
    [data-testid="stCheckbox"] input:checked + div {{
      background-color: {t['accent']} !important;
      border-color: {t['accent']} !important;
    }}
    [data-testid="stCheckbox"] label p {{
      color: {t['ink']} !important;
    }}

    /* Goals & History */
    .ledger-goal-card {{ padding: 0.9rem 1rem !important; }}
    .ledger-progress-track {{ height: 6px !important; background: {t['soft']} !important; border-radius: 99px !important; margin: 0.4rem 0 !important; }}
    .ledger-progress-fill {{ height: 100%; background: {t['accent']} !important; border-radius: 99px !important; }}
    .goal-name {{ font-size: 0.84rem !important; font-weight: 700 !important; }}
    .goal-meta, .goal-category, .goal-card-bottom, .history-numbers {{ color: {t['muted']} !important; font-size: 0.74rem !important; }}
    .history-row {{
      display: flex; align-items: center; justify-content: space-between;
      padding: 0.85rem 1rem !important;
    }}
    .history-month {{ font-weight: 700 !important; font-size: 0.86rem !important; }}
    .score-trend-card {{ padding: 0.85rem !important; }}

    /* Buttons (including Download Button) */
    .stButton > button,
    .stFormSubmitButton > button,
    [data-testid="stDownloadButton"] > button {{
      background: {t['card']} !important;
      background-color: {t['card']} !important;
      color: {t['ink']} !important;
      border: 1px solid {t['line']} !important;
      border-radius: 10px !important;
      min-height: 2.5rem !important;
      font-size: 0.82rem !important;
      font-weight: 700 !important;
      width: 100% !important;
    }}
    .stButton > button *,
    .stFormSubmitButton > button *,
    [data-testid="stDownloadButton"] > button * {{
      color: inherit !important;
    }}
    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {{
      border-color: {t['accent']} !important;
      color: {t['accent']} !important;
    }}
    .stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"],
    .stFormSubmitButton > button {{
      background: {primary_btn_bg} !important;
      background-color: {primary_btn_bg} !important;
      color: #FFFFFF !important;
      border-color: {primary_btn_bg} !important;
    }}
    .stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover {{
      background: #6346A3 !important;
      background-color: #6346A3 !important;
      color: #FFFFFF !important;
    }}

    /* Theme Toggle Icon Button */
    div.st-key-toggle_appearance_icon button {{
      background: {t['soft']} !important;
      color: {t['accent']} !important;
      border: 1px solid {t['line']} !important;
      font-size: 1.15rem !important;
      padding: 0 !important;
    }}

    /* Auth Cover */
    .ledger-cover {{
      background: {t['cover_bg']} !important;
      border: 1px solid {t['line']} !important;
      border-radius: 16px !important;
      padding: 2rem 1.6rem !important;
      margin-bottom: 0.7rem !important;
    }}
    .ledger-cover .title {{
      font-family: 'DM Serif Display', serif !important;
      font-size: 2.1rem !important;
      color: {t['ink']} !important;
      line-height: 1.05 !important;
    }}
    .ledger-cover .rule {{ background: {t['accent']} !important; height: 2px !important; width: 42px !important; margin: 0.75rem 0 !important; }}
    .ledger-cover .sub {{ color: {t['muted']} !important; font-size: 0.82rem !important; }}

    @media (max-width: 800px) {{
      .block-container {{ max-width: 100% !important; padding: 0.85rem 0.8rem 3rem !important; }}
      .score-layout {{ display: block; }}
      .score-big {{ font-size: 3rem !important; }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return t