from pathlib import Path
import streamlit as st
from demo import inference
from demo.components import booking, predictions
from demo.registry import registry


def render():
    state = st.session_state
    css = Path(__file__).parents[1] / "assets/live.css"
    st.html(f"<style>{css.read_text()}</style>")
    focus = state.focus
    st.title("Live Prediction", anchor=False)
    st.caption("Enter one booking for pricing, cancellation risk and segmentation.")
    left, right = st.columns(2)
    left.button("Load Example Booking", icon=":material/history:", width="stretch",
                on_click=booking.replace_booking, args=(True,), key="load_example")
    right.button("Reset Form", icon=":material/restart_alt:", width="stretch",
                 on_click=booking.replace_booking, args=(False,), key="reset_booking")
    entries = registry()
    with st.spinner("Checking fitted models…"):
        categories, unavailable = booking.options(entries)
    if state.get("load_error"):
        st.error(state.load_error)
    if unavailable:
        st.warning("Unavailable models · " + ", ".join(entries[mid]["display"] for mid in sorted(unavailable)))
    notice = st.empty()
    draft = booking.inputs(categories)
    if state.get("example_loaded"):
        notice.caption("Historical development example · Row 8107 · Used in model development")
    else:
        notice.caption("Open Additional Booking Details for channel, deposit and history inputs.")
    if focus:
        color = {"regression":"teal", "classification":"blue", "clustering":"purple"}[focus]
        st.html(f"""<style>
            .st-key-models .st-key-task_{focus} label p {{color:var(--{color});font-weight:650}}
            .st-key-models .st-key-task_{focus} {{border-top:3px solid var(--{color}) !important}}
        </style>""")
        st.caption("Shortcut focus · " + booking.TASKS[focus] + " · All three tasks will run.")
    selected, compare = booking.model_controls(entries,unavailable)
    snapshot = (draft,selected,compare)
    if state.get("submitted") and state.submitted["snapshot"] != snapshot:
        del state.submitted
        st.caption("Inputs changed. Analyze the booking again for updated results.")
    if st.button("Analyze Booking", type="primary", icon=":material/bolt:", width="stretch",key="analyze"):
        state.pop("submitted",None)
        with st.spinner("Analyzing your booking…"):
            try:
                report = inference.analyze_booking(draft, selected, compare)
                state.submitted = {"snapshot":snapshot,"report":report}
            except Exception:
                st.error("Unable to analyze this booking. Check System Status and review the booking details.")
    if state.get("submitted"):
        predictions.render(state.submitted["report"],focus)
