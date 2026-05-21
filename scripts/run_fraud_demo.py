import sys
from pathlib import Path
import pandas as pd

# Ensure we can import from src
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.fraud.service import run_fraud_analysis_for_ticker
from src.evaluation.eval_fraud import plot_fraud_case

def run_demo():
    """
    Run the Phase 1 Fraud Detection Demo for JAMN, OST, SMLP, SNDL.
    """
    cases = [
        {
            "ticker": "JAMN",
            "start": "2010-01-01",
            "end": "2012-12-31",
            "pump_start": "2011-01-01",
            "pump_end": "2011-09-30",
            "label": "fraud"
        },
        {
            "ticker": "OST",
            "start": "2025-04-01",
            "end": "2025-09-30",
            "pump_start": "2025-05-15",
            "pump_end": "2025-07-15",
            "label": "fraud"
        },
        {
            "ticker": "SMLP",
            "start": "2023-01-01",
            "end": "2025-10-31",
            "pump_start": None,
            "pump_end": None,
            "label": "normal"
        },
        {
            "ticker": "SNDL",
            "start": "2023-01-01",
            "end": "2025-10-31",
            "pump_start": None,
            "pump_end": None,
            "label": "normal"
        },
    ]

    print("=== Phase 1: Fraud Detection Demo ===")
    
    for case in cases:
        ticker = case["ticker"]
        print(f"\nProcessing {ticker} ({case['label']})...")
        
        # Run Pipeline via Service
        result = run_fraud_analysis_for_ticker(
            ticker=ticker,
            start=case["start"],
            end=case["end"],
            pump_start=case["pump_start"],
            pump_end=case["pump_end"],
            use_cache=False, # Force run for demo script
            project_root_override=project_root
        )
        
        if result.total_points == 0:
            print(f"Skipping {ticker} (no data).")
            continue

        # Console Summary
        print(f"  Total Data Points: {result.total_points}")
        print(f"  Total Anomalies:   {result.total_anomalies}")
        print(f"  Anomaly Ratio:     {result.anomaly_ratio:.2%}")
        
        if result.pump_start and result.pump_end:
            print(f"  Anomalies in Pump Window ({result.pump_start} to {result.pump_end}): {result.in_pump_window_count}")
            # Calculate simple precision proxy for console
            if result.total_anomalies > 0:
                prec = result.in_pump_window_count / result.total_anomalies
                print(f"  Precision Proxy:   {prec:.2%}")
        
        # Save Plots
        out_plot = project_root / "reports" / "figures" / "fraud" / f"{ticker}_anomalies.png"
        
        # We need to manually add 'is_pump_window' to df for plot_fraud_case if we want shading
        # The service returns the df with features + scores, but maybe not the label column
        # Let's add it ad-hoc for plotting
        df_plot = result.anomalies_df.copy()
        if case["pump_start"]:
            mask = (df_plot.index >= case["pump_start"]) & (df_plot.index <= case["pump_end"])
            df_plot['is_pump_window'] = mask.astype(int)
        else:
            df_plot['is_pump_window'] = 0
            
        plot_fraud_case(df_plot, ticker, save_path=str(out_plot))

    print("\n=== Demo Complete ===")

if __name__ == "__main__":
    run_demo()
