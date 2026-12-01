import sys, os
sys.path.insert(0, os.path.abspath("."))
from pipeline.model_registry import get_metrics_summary_dataframe
df = get_metrics_summary_dataframe()
print(df.to_string())

