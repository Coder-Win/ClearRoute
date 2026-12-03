"""Sub-Module 6.2: Arrival-Time Probability Engine & Diversion Metrics."""
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

REPORTS_DIR = Path("reports/routing")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_simulate_survival_curve(
    max_time_mins: float = 180.0,
    curve_csv_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load Phase 1 survival curve if available; otherwise use smooth baseline curve."""
    if curve_csv_path and curve_csv_path.exists():
        df = pd.read_csv(curve_csv_path)
        if {"time_min", "survival_prob"}.issubset(df.columns):
            t_arr = np.asarray(df["time_min"], dtype=float)
            p_arr = np.clip(np.asarray(df["survival_prob"], dtype=float), 0.0, 1.0)
            return t_arr, p_arr

    time_axis = np.linspace(0.0, max_time_mins, num=400)
    survival_probs = 1.0 - (1.0 / (1.0 + np.exp(-0.12 * (time_axis - 45.0))))
    survival_probs = np.clip(survival_probs, 0.0, 1.0)
    return time_axis, survival_probs


def calculate_arrival_time(distance_km: float, speed_kmh: float) -> float:
    """Calculate ETA (T_arrive) in minutes."""
    if speed_kmh <= 0:
        return 999.0
    return (max(0.0, distance_km) / speed_kmh) * 60.0


def evaluate_persistence_probability(
    time_axis: np.ndarray,
    survival_probs: np.ndarray,
    t_arrive: float,
    threshold: float = 0.05,
) -> tuple[float, bool, float]:
    """Interpolate S(t) safely at t_arrive without wild cubic extrapolation."""
    t0 = time.perf_counter()
    print("\n--- [INTERMEDIATE STEP 1] Interpolating Survival Curve ---")

    if t_arrive <= float(time_axis[0]):
        p_active = float(survival_probs[0])
    elif t_arrive >= float(time_axis[-1]):
        p_active = float(survival_probs[-1])
    else:
        curve_fn = interp1d(
            time_axis,
            survival_probs,
            kind="cubic",
            bounds_error=False,
            fill_value=(float(survival_probs[0]), float(survival_probs[-1])),
        )
        p_active = float(curve_fn(t_arrive))

    p_active = max(0.0, min(1.0, p_active))
    routing_required = p_active >= threshold
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    print(f"[OUTPUT] T_arrive (Vehicle ETA): {t_arrive:.1f} minutes")
    print(f"[OUTPUT] P_active at arrival: {p_active * 100:.1f}%")
    print("\n--- [INTERMEDIATE STEP 2] Routing Logic Gate Execution ---")
    decision = (
        "INITIATE DETOUR (TRIGGER YEN / EBKSP - SUB-MODULES 6.4–6.5)"
        if routing_required
        else "MAINTAIN HIGHWAY ROUTE (BYPASS DETOUR)"
    )
    print(f"[OUTPUT] DECISION: {decision} ({runtime_ms:.3f} ms)")
    return p_active, routing_required, runtime_ms


def compute_diversion_accuracy_metrics(
    eta_minutes_list: list[float],
    predicted_p_active: list[float],
    true_remaining_duration_mins: list[float],
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compute Unnecessary Diversion Rate (UDR) and Missed Diversion Rate (MDR)."""
    rows = []
    for eta, p_pred, rem_dur in zip(
        eta_minutes_list, predicted_p_active, true_remaining_duration_mins
    ):
        actually_active_at_arrival = rem_dur > eta
        pred_divert = p_pred >= threshold
        rows.append(
            {
                "eta_min": eta,
                "p_active_pred": p_pred,
                "true_rem_min": rem_dur,
                "actually_active": actually_active_at_arrival,
                "pred_divert": pred_divert,
            }
        )

    df = pd.DataFrame(rows)
    total_count = max(1, len(df))

    unnecessary_always = int((~df["actually_active"]).sum())
    missed_always = 0

    unnecessary_prop = int((df["pred_divert"] & (~df["actually_active"])).sum())
    missed_prop = int(((~df["pred_divert"]) & df["actually_active"]).sum())

    summary = pd.DataFrame(
        [
            {
                "Policy": "Always Reroute (Naive)",
                "UDR": round(unnecessary_always / total_count, 4),
                "MDR": round(missed_always / total_count, 4),
            },
            {
                "Policy": "Persistence-Aware P(T > ETA)",
                "UDR": round(unnecessary_prop / total_count, 4),
                "MDR": round(missed_prop / total_count, 4),
            },
        ]
    )
    out_csv = REPORTS_DIR / "udr_mdr_comparison.csv"
    summary.to_csv(out_csv, index=False)
    print("\n[OUTPUT] UDR / MDR Diversion Policy Comparison:")
    print(summary.to_string(index=False))
    print(f"[OUTPUT] Saved UDR/MDR table to {out_csv}")
    return summary


def generate_survival_intercept_chart(
    time_axis: np.ndarray,
    survival_probs: np.ndarray,
    t_arrive: float,
    p_active: float,
) -> None:
    """Generate visual survival curve with ETA intersection."""
    print("\n--- [INTERMEDIATE STEP 3] Generating Visual Intercept Chart ---")
    plt.figure(figsize=(10, 6))
    plt.plot(
        time_axis,
        survival_probs * 100.0,
        color="#2c3e50",
        linewidth=3,
        label="Survival Curve S(t)",
    )
    plt.axvline(
        x=t_arrive,
        color="#e74c3c",
        linestyle="--",
        linewidth=2,
        label=f"Vehicle ETA ({t_arrive:.1f} min)",
    )
    plt.axhline(y=p_active * 100.0, color="#e74c3c", linestyle=":", linewidth=2)
    plt.scatter([t_arrive], [p_active * 100.0], color="#c0392b", s=100, zorder=5)

    plt.title(
        "Arrival-Time Persistence Probability $P(T > \\mathrm{ETA})$",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Time Elapsed Since Incident (Minutes)", fontsize=12)
    plt.ylabel("Probability Incident Is Still Active (%)", fontsize=12)
    plt.fill_between(time_axis, 0, survival_probs * 100.0, alpha=0.1, color="#3498db")
    plt.xlim(0, max(time_axis))
    plt.ylim(0, 105)
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)

    chart_path = REPORTS_DIR / "survival_intercept.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OUTPUT] Chart saved to {chart_path}")
    print("\n[SUCCESS] Sub-Module 6.2 Complete.")


if __name__ == "__main__":
    DISTANCE_KM = 42.0
    SPEED_KMH = 60.0
    times, probs = load_or_simulate_survival_curve(max_time_mins=180.0)
    eta_minutes = calculate_arrival_time(DISTANCE_KM, SPEED_KMH)
    p_act, _, eta_ms = evaluate_persistence_probability(
        times, probs, eta_minutes, threshold=0.05
    )
    generate_survival_intercept_chart(times, probs, eta_minutes, p_act)

    # Evaluate UDR & MDR across a representative set of arrival ETAs and remaining durations
    rng = np.random.default_rng(42)
    sample_etas = rng.uniform(15.0, 90.0, size=100)
    sample_rem = rng.exponential(scale=45.0, size=100)
    sample_preds = [
        float(
            np.clip(
                interp1d(
                    times,
                    probs,
                    kind="cubic",
                    bounds_error=False,
                    fill_value=(float(probs[0]), float(probs[-1])),
                )(e),
                0.0,
                1.0,
            )
        )
        for e in sample_etas
    ]
    compute_diversion_accuracy_metrics(
        eta_minutes_list=sample_etas.tolist(),
        predicted_p_active=sample_preds,
        true_remaining_duration_mins=sample_rem.tolist(),
        threshold=0.05,
    )
    print(f"[RUNTIME] ETA Engine evaluation time: {eta_ms:.3f} ms")