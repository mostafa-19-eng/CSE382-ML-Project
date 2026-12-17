"""One input, with validation scoped to the fitted columns requested."""
from dataclasses import asdict, dataclass
from datetime import date, datetime
from math import isfinite
from typing import Optional, Union
import pandas as pd

MONTHS = "January February March April May June July August September October November December".split()
GUESTS = ("Adults", "Children", "Babies")
TEXT = {"Meal", "Country", "MarketSegment", "DistributionChannel",
        "ReservedRoomType", "DepositType", "CustomerType"}
DATE_FIELDS = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth")


@dataclass(frozen=True)
class BookingInput:
    ArrivalDate: Optional[Union[date, str]] = None
    LeadTime: Optional[int] = None
    StaysInWeekendNights: Optional[int] = None
    StaysInWeekNights: Optional[int] = None
    Adults: Optional[int] = None
    Children: Optional[int] = None
    Babies: Optional[int] = None
    ReservedRoomType: Optional[str] = None
    Meal: Optional[str] = None
    Country: Optional[str] = None
    CustomerType: Optional[str] = None
    MarketSegment: Optional[str] = None
    DistributionChannel: Optional[str] = None
    Agent: Optional[int] = None
    Company: Optional[int] = None
    IsRepeatedGuest: Optional[int] = None
    PreviousCancellations: Optional[int] = None
    PreviousBookingsNotCanceled: Optional[int] = None
    DepositType: Optional[str] = None
    ADR: Optional[float] = None
    DaysInWaitingList: Optional[int] = None
    RequiredCarParkingSpaces: Optional[int] = None
    TotalOfSpecialRequests: Optional[int] = None


def calendar_features(day):
    # Week 1 contains January 1. Each subsequent Sunday starts a new week.
    jan = date(day.year, 1, 1)
    week = 1 + ((day - jan).days + (jan.weekday() + 1) % 7) // 7
    return dict(zip(DATE_FIELDS, (day.year, MONTHS[day.month - 1], week, day.day)))


def normalize(booking):
    values, errors = {}, {}
    for key, raw in asdict(booking).items():
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors[key] = "Enter the known booked ADR." if key == "ADR" else f"Enter {key}."
        elif key == "ArrivalDate":
            try:
                day = raw if isinstance(raw, date) else date.fromisoformat(raw)
                if isinstance(day, datetime):
                    day = day.date()
                values[key] = day.isoformat()
                values.update(calendar_features(day))
            except (ValueError, TypeError):
                errors[key] = "Enter a valid arrival date (YYYY-MM-DD)."
        elif key in TEXT:
            values[key] = str(raw).strip()
        else:
            try:
                number = float(raw)
                if not isfinite(number) or number < 0 or isinstance(raw, bool) and key != "IsRepeatedGuest":
                    raise ValueError
                if key == "ADR":
                    if number == 0:
                        raise ValueError
                    values[key] = number
                else:
                    if not number.is_integer() or number > 2**31-1 or (key == "IsRepeatedGuest" and number > 1):
                        raise ValueError
                    values[key] = int(number)
            except (ValueError, TypeError, OverflowError):
                errors[key] = ("Enter a positive booked ADR." if key == "ADR" else
                               "Choose 0 or 1." if key == "IsRepeatedGuest" else
                               f"Enter a nonnegative whole number for {key}.")
    if all(k in values for k in GUESTS):
        values["TotalGuests"] = sum(values[k] for k in GUESTS)
        if not values["TotalGuests"]:
            errors["Adults"] = "At least one guest is required."
    return values, errors


def category_map(pre):
    group = "cat" if "cat" in pre.named_transformers_ else "category"
    columns = next(cols for name, _, cols in pre.transformers if name == group)
    enc = pre.named_transformers_[group].steps[-1][1]
    mappings = {}
    for col, learned in zip(columns, enc.categories_):
        options = {}
        for raw in learned:
            label = str(raw).strip() if col in TEXT else int(raw)
            if label in options:
                raise ValueError(f"Ambiguous fitted category for {col}: {label}")
            options[label] = raw
        mappings[col] = options
    return mappings


def frame(values, errors, entry, obj, meta):
    columns = meta[entry["schema"]]
    required = set(columns) - set(DATE_FIELDS) - {"TotalGuests"}
    required.update(("ArrivalDate", *GUESTS))
    failures = [msg for field, msg in errors.items() if field in required]
    if failures:
        raise ValueError(" ".join(failures))
    row = {k: values[k] for k in columns}
    if entry["task"] == "regression":
        members = obj["voter"].named_estimators_
        pipelines = [members[entry["member"]]] if "member" in entry else list(members.values())
        if entry["id"] == "hybrid":
            pipelines.append(obj["residual"])
    else:
        pipelines = [obj]
    for pipeline in pipelines:
        for col, options in category_map(pipeline[0]).items():
            label = values[col]
            if label not in options:
                raise ValueError(f"Unsupported {col} '{label}'. Choose a fitted value for {entry['display']}.")
            row[col] = options[label]
    return pd.DataFrame([row], columns=columns).astype({k: meta["dtypes"][k] for k in columns})
