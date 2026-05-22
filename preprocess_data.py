import pandas as pd
df = pd.read_csv("system_metrics.csv")
df = df.rename(columns={"timestamp":"date"})
cols = ["date","cpu_percent","memory_total_gb","memory_used_gb","memory_percent","disk_read_mbps","disk_write_mbps","net_sent_mbps","net_recv_mbps","disk_usage_percent"]
df = df[cols]
df.to_csv("system_metrics_clean.csv",index=False)
print(f"Saved: {len(df)} rows, {len(df.columns)-1} features")
