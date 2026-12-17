import streamlit as st
from demo.components import analytics as ui
from demo.services import analytics as a
from demo.registry import registry


def architecture(data, hybrid):
    voter = data["voting_regressor"]
    weights = voter["weights"]
    stages = [("Tuned models","Random Forest · XGBoost · HistGradientBoosting"),
              ("Voting prediction","Weighted mean · "+" : ".join(map(str,weights)))]
    if hybrid:
        rec=data["hybrid_residual_model"]
        stages.extend([(rec["residual_model"],f"{rec['oof_folds']} grouped folds · out-of-fold residual targets"),
                       ("Corrected ADR",f"Vote + {rec['correction_weight']} × predicted residual")])
    st.subheader("How the estimate is built",anchor=False)
    st.html('<section class="flow">'+'<i>→</i>'.join(f"<div><b>{name}</b><span>{text}</span></div>"
            for name,text in stages)+'</section>')
    st.caption("XGBoost omits Country. The residual pipeline uses those same inputs plus the voting estimate as BasePrediction."
               if hybrid else "Each fitted member contributes one prediction. XGBoost omits Country.")


@ui.page("Regression","Historical daily rate experiments · Hybrid Residual was selected before the final test.")
def render():
    data=ui.records("regression")
    mid=ui.select("Regressor",a.REG,"regressor")
    versions=a.pair(mid,data)
    chosen=next(reversed(versions.values()))
    if not chosen:
        st.warning("Selected experiment unavailable.")
        return
    st.subheader("Validation · "+list(versions)[-1],anchor=False)
    ui.cards({k:chosen["validation_metrics"].get(k) for k in a.ERRORS})
    if mid=="linear":
        st.caption("Provisional baseline on cleaned bookings with duplicates. Final scores and fit time were not recorded.")
    else:
        st.caption("Grouped split on the original booking inputs. Lower MAE and RMSE indicate smaller errors.")
    if mid in ("hybrid","voting") and "voting_regressor" in data:
        architecture(data,mid=="hybrid")
    if len(versions)>1:
        ui.compare(a.comparison(data,[mid],"validation_metrics"),a.ERRORS)
    if mid!="linear":
        final=data.get("final_test_regression",{})
        name=registry()[mid]["final"]
        st.subheader("Final test · development refit",anchor=False)
        scores=final.get("final_test_metrics",{}).get(name,{})
        ui.cards({k:scores.get(k) for k in a.ERRORS},"final")
        st.caption(f"Full holdout · {final.get('final_test_rows',ui.NA)} rows. Reported for documentation only.")
        with st.expander("Overlap-free diagnostics"):
            st.write("Removing Country can reveal matching inputs across partitions. These subsets exclude matching rows.")
            val=a.comparison(data,[mid],"overlap")
            if not val.empty:
                st.caption("Validation subset")
                ui.table(val)
            if mid=="xgb" and chosen.get("v2_vs_v3_same_overlap_free_validation_rows"):
                diag=chosen["v2_vs_v3_same_overlap_free_validation_rows"]
                st.caption(f"Paired comparison on {diag['validation_rows_compared']:,} validation rows")
                ui.table([{"Variant":k,**v} for k,v in diag.items() if k.startswith(("v2_","v3_"))])
            st.caption(f"Final test subset · {final.get('final_test_19_feature_overlap_free_rows',ui.NA)} rows")
            ui.table([final.get("final_test_overlap_free_metrics",{}).get(name,{})])
    with st.expander("Training, cross-validation and parameters"):
        ui.cv_table(versions)
        for stage,rec in versions.items():
            if rec:
                st.write(f"**{stage}**")
                st.write(a.timing(rec) or "Time unavailable.")
                if rec.get("search"):
                    ui.parameters(rec)
                else:
                    st.json(rec.get("model_parameters") or rec.get("model_versions") or
                            {k:rec[k] for k in ("model","base_model","residual_model","oof_folds","correction_weight") if k in rec})
    ui.historical_versions(data)
