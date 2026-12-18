"""Booking controls. Persistent values live outside Streamlit's widget lifecycle."""
from dataclasses import fields
from datetime import date
import streamlit as st

from demo.inference import BookingInput
from demo.inference.booking import category_map, MONTHS, TEXT
from demo.services import artifacts, results
from demo.registry import LIVE, defaults, registry

LABELS = {
    "ArrivalDate":"Arrival date", "LeadTime":"Lead time (days)",
    "StaysInWeekendNights":"Weekend nights", "StaysInWeekNights":"Week nights",
    "Adults":"Adults", "Children":"Children", "Babies":"Babies",
    "Meal":"Meal", "ReservedRoomType":"Reserved room type",
    "Country":"Country", "CustomerType":"Customer type",
    "MarketSegment":"Market segment", "DistributionChannel":"Distribution channel",
    "Agent":"Agent ID", "Company":"Company ID", "DepositType":"Deposit type",
    "IsRepeatedGuest":"Returning guest", "PreviousCancellations":"Previous cancellations",
    "PreviousBookingsNotCanceled":"Previous stays without cancellation",
    "DaysInWaitingList":"Waiting list (days)", "TotalOfSpecialRequests":"Special requests",
    "RequiredCarParkingSpaces":"Parking spaces",
    "ADR":"Known booked ADR — required for cancellation prediction.",
}
TASKS = {"regression":"Price Prediction", "classification":"Cancellation Risk",
         "clustering":"Customer Segment"}
INITIAL = {f.name:None for f in fields(BookingInput)}
INITIAL.update(IsRepeatedGuest=False, Children=0, Babies=0, PreviousCancellations=0,
               PreviousBookingsNotCanceled=0, DaysInWaitingList=0, TotalOfSpecialRequests=0,
               RequiredCarParkingSpaces=0)


def example():
    # P2 verified this row against each supervised partition for this exact CSV.
    path = artifacts.ROOT / artifacts.DATA
    if artifacts.digest(path, artifacts.stamp(path)) != "8822dad045ee42f404534c0531656d52e53eeea654552a24df50a66d975226da":
        raise ValueError("Example dataset changed")
    row = results.dataset().loc[8107]
    booking = {}
    for key in INITIAL:
        if key == "ArrivalDate":
            value = date(int(row.ArrivalDateYear), MONTHS.index(row.ArrivalDateMonth)+1,
                         int(row.ArrivalDateDayOfMonth))
        elif key in TEXT:
            value = row[key].strip()
        elif key == "IsRepeatedGuest":
            value = bool(row[key])
        else:
            value = float(row[key]) if key == "ADR" else int(row[key])
        booking[key] = value
    return booking


def replace_booking(use_example):
    state = st.session_state
    try:
        values = example() if use_example else INITIAL.copy()
    except (OSError, ValueError, KeyError):
        state.load_error = "The example could not be verified. Check the local dataset in System Status."
        return
    state.booking = values
    state.example_loaded = use_example
    state.pop("load_error", None)
    state.pop("submitted", None)
    for key in list(state):
        if key.startswith("field_") or (not use_example and key.startswith("pick_")):
            del state[key]
    if not use_example:
        for task, model in defaults(registry()).items():
            state[f"pick_{task}"] = model
        state.pick_compare = False
        state.pop("choices", None)


def options(entries):
    """Use the union so a missing classifier never removes regression choices."""
    categories, unavailable, seen = {}, set(), set()
    for entry in entries.values():
        if entry["task"] not in LIVE or not entry["artifact"]:
            continue
        try:
            obj, _, _ = artifacts.load(entry)
            if entry["path"] in seen:
                continue
            pre = obj["voter"].estimators_[0][0] if entry["task"] == "regression" else obj[0]
            for col, mapping in category_map(pre).items():
                categories.setdefault(col, set()).update(mapping)
            seen.add(entry["path"])
        except (artifacts.ArtifactError, ValueError):
            unavailable.add(entry["id"])
    return categories, unavailable


def inputs(categories):
    state = st.session_state
    draft = {**INITIAL, **state.booking}
    values = {}

    def group(*names):
        for col, name in zip(st.columns(len(names)), names):
            key = "field_" + name
            label = LABELS[name]
            if key not in state:
                state[key] = draft[name]
            if name == "ArrivalDate":
                value = col.date_input(label, value=None, min_value=date(1900,1,1),
                                       max_value=date(2100,12,31), key=key, format="DD/MM/YYYY")
            elif name == "IsRepeatedGuest":
                value = col.checkbox(label, key=key)
            elif name in TEXT or name in ("Agent","Company"):
                choices = sorted(categories.get(name, ()))
                if draft[name] is not None and draft[name] not in choices:
                    choices.append(draft[name])
                    col.caption("Value unavailable in the current fitted categories.")
                value = col.selectbox(label, choices, index=None, key=key, disabled=not choices)
            elif name == "ADR":
                value = col.number_input(label, value=None, min_value=0.0, step=0.01, key=key,
                                         placeholder="Enter the agreed daily rate")
            else:
                value = col.number_input(label, value=None, min_value=0, step=1, key=key)
            values[name] = value

    with st.container(border=True, key="stay"):
        st.markdown("**Arrival & stay**")
        group("ArrivalDate","LeadTime","StaysInWeekendNights","StaysInWeekNights")
        st.markdown("**Guests, room & meal**")
        group("Adults","Children","Babies","ReservedRoomType","Meal")
        st.markdown("**Customer & booked rate**")
        group("Country","CustomerType","ADR")
        group("IsRepeatedGuest")
        with st.expander("Additional Booking Details", expanded=not state.get("example_loaded",False)):
            group("MarketSegment","DistributionChannel","DepositType")
            group("Agent","Company","DaysInWaitingList")
            group("PreviousCancellations","PreviousBookingsNotCanceled")
            group("TotalOfSpecialRequests","RequiredCarParkingSpaces")
    if values != draft:
        state.example_loaded = False
        state.booking = values
    return BookingInput(**values)


def model_controls(entries, unavailable):
    state = st.session_state
    prev = state.get("choices", {})
    selected, comparisons = {}, {}
    initial = defaults(entries)

    def label(mid):
        item = entries[mid]
        suffix = " · unavailable" if mid in unavailable else " · analysis only" if not item["artifact"] else ""
        return item["display"] + suffix

    with st.container(border=True, key="models"):
        st.markdown("**Model selection**")
        for col, task in zip(st.columns(3), LIVE):
            ids = [mid for mid, e in entries.items() if e["task"] == task]
            default = initial.get(task)
            if default in ids:
                ids.insert(0,ids.pop(ids.index(default)))
            chosen = prev.get(task,default)
            with col.container(key="task_" + task):
                current = st.selectbox(TASKS[task], ids, format_func=label, key="pick_"+task,
                                       index=ids.index(chosen) if chosen in ids else 0)
                selected[task] = current
                if current in unavailable:
                    st.caption("Unavailable · Check System Status.")
                elif not entries[current]["artifact"]:
                    st.caption("Historical analysis only. Choose K-Means for a live assignment.")
        if any(e["selection"] == "provisional" for e in entries.values()):
            st.markdown("Official classification and clustering defaults are pending team confirmation.")
        compare = st.toggle("Compare Models", value=prev.get("compare",False), key="pick_compare")
        if compare:
            for col, task in zip(st.columns(2), ("regression","classification")):
                ids = [k for k,e in entries.items() if e["task"] == task and k != selected[task]
                       and "compare" in e["capabilities"] and k not in unavailable]
                choices = prev.get("comparisons",{}).get(task,ids)
                comparisons[task] = col.multiselect("Additional "+task+" models", ids,
                    default=[m for m in choices if m in ids], format_func=label, key="pick_more_"+task)
    state.choices = dict(selected,compare=compare,comparisons=comparisons)
    return selected, comparisons
