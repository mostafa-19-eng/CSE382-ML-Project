# HotelIQ unified booking service

Activate the environment described in [demo_artifacts.md](demo_artifacts.md) from the demo worktree root. Use the same process for multiple requests to reuse verified local pipelines.

```python
from demo.inference import BookingInput, analyze_booking

booking = BookingInput(
    ArrivalDate="2016-08-09", LeadTime=142,
    StaysInWeekendNights=0, StaysInWeekNights=3,
    Adults=2, Children=1, Babies=0,
    ReservedRoomType="A", Meal="BB", Country="ESP", CustomerType="Transient",
    MarketSegment="Online TA", DistributionChannel="TA/TO", Agent=9, Company=0,
    IsRepeatedGuest=0, PreviousCancellations=0, PreviousBookingsNotCanceled=0,
    DepositType="No Deposit", ADR=130.5, DaysInWaitingList=0,
    RequiredCarParkingSpaces=0, TotalOfSpecialRequests=1,
)
report = analyze_booking(
    booking,
    model_selection={"regression":"hybrid", "classification":"hgb", "clustering":"kmeans"},
    comparison_options={"regression":["voting","xgb","rf","hist"], "classification":["dt","mlp"]},
)
```

The example uses development row 8107. A missing selection uses the defaults in [models.json](../demo/registry/models.json). An explicit selection runs only the requested tasks. Official selections take priority over provisional ones. Use one booking across tasks. The booked ADR comes from the user. It is never inferred from the estimated rate.

The report has booking, selected, tasks, warnings and errors fields. Each task has a status of ok, analysis_only, invalid, unavailable or failed. Read comparisons by model ID and check each status separately. An invalid primary model can still have valid comparisons. Historical results are separate from live values. For decision trees and MLP the historical split is test. For the boosting classifier it is validation. Never rank them together as a single evaluation.

Inputs use English month names derived from a date. January 1 always falls in week 1 and Sunday begins the next week. The arrival warning uses the observed deduplicated dataset range. Guest counts are required even for segmentation because TotalGuests must be computed. Use explicit zero counts when applicable. Agent and Company are integral identifiers represented as floats in the fitted classification encoders. The supervised label mapping strips display padding only. K-Means uses trimmed categories. Model-specific unknown and ambiguous labels produce validation errors.

Use `demo.services.status.system_status()` for availability and `demo.services.results` for dataset, statistics, figures, supervised, clustering, reductions and optimization queries. Historical files and fitted objects are local. Never accept an artifact path or serialized file from a booking request. The loader trusts the local P1 manifests. Checksums are integrity checks, not authentication. Source drift is reported in provenance. Changed clustering assignments require reconciliation before live assignment.

Run the backend and P1 checks with `python -m pytest -q tests/test_demo_inference.py tests/test_demo_artifacts.py`. These tests require the P1 artifacts and perform no fitting.
