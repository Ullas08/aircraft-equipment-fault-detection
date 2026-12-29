# Aircraft Equipment Fault Detection — implementation folder

The [main project README](../README.md) is the canonical guide for installation, dataset generation, model evaluation, recorded results, limitations, attribution and references. Follow that guide instead of older setup instructions.

From this folder, install `requirements.txt`, run `python src/run_pipeline.py --dataset synthetic`, and launch `streamlit run app/app.py`. For macOS installations that require OpenMP for XGBoost, install the appropriate OpenMP runtime before running the pipeline.

The saved results and dashboard are academic prototype results, not operational aircraft diagnostics. The recorded F1 score is 0.899, below the stated 0.90 target.
