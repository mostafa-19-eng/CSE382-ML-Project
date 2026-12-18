# HotelIQ Live Prediction

Start the application from the worktree root with the demo environment active.

```bash
source .venv-demo/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.cache/mpl"
python -m streamlit run app.py
```

Open Live Prediction directly or use any prediction shortcut on Home. Each shortcut highlights one task. Analyze Booking runs all three selected tasks together.

## Demonstration

Load Example Booking fills every field from historical development row 8107. The dataset checksum guards the row identity. The partition tests verify membership in the regression development split and the three classification training splits. Loading never submits. This example demonstrates inference and cannot measure generalization.

Review Additional Booking Details, then select models. Compare Models initially includes the other available supervised choices. Remove any unwanted choices before submitting. Click Analyze Booking once and scroll down for results. A missing known booked ADR leaves pricing and supported segmentation available. Entering a predicted rate automatically would change the cancellation question, so the classifier receives only the booked rate entered on the form.

## Initial state and reset

Reset Form clears all submitted results and restores registry defaults, with comparisons off. Returning guest is unchecked. Children, babies, previous cancellations, previous bookings without cancellation, days on the waiting list, parking spaces and special requests start at zero. Confirm those values before submission. All other booking fields start blank. Agent and company are fitted identifiers, where zero represents a missing identifier in the cleaned data.

The page keeps the draft separately from the last submitted booking, models, comparison choices and report. Committed widget changes clear the previous results. Navigation within the same Streamlit session preserves the draft and matching results. Reloading the browser may start a new session.

Recorded metrics describe historical experiments. Classification validation and test splits remain distinct. The stay estimate multiplies predicted daily rate by total nights without inferring currency, fees or taxes. Agglomerative clustering and DBSCAN have historical results only.
