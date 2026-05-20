import psutil, time, csv, os as osmod
from datetime import datetime

OUTPUT_FILE = "system_metrics.csv"
INTERVAL = 0.2

disk_io_prev = psutil.disk_io_counters()
net_io_prev = psutil.net_io_counters()
timestamp_prev = time.time()

HEADER = ["timestamp","cpu_percent","cpu_per_core","memory_total_gb","memory_used_gb","memory_percent","disk_read_mbps","disk_write_mbps","net_sent_mbps","net_recv_mbps","disk_usage_percent","uptime_seconds"]

if not osmod.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE,"w",newline="") as f:
        csv.writer(f).writerow(HEADER)

print(f"[{datetime.now().isoformat()}] Start -> {OUTPUT_FILE}")

try:
    while True:
        ts, now = datetime.now().isoformat(), time.time()
        cpu = psutil.cpu_percent(interval=0.1)
        cores = ",".join(str(p) for p in psutil.cpu_percent(interval=0.1, percpu=True))
        mem = psutil.virtual_memory()
        dio = psutil.disk_io_counters()
        dt = now - timestamp_prev
        rmb = (dio.read_bytes - disk_io_prev.read_bytes) / 1048576 / dt if dt>0 else 0
        wmb = (dio.write_bytes - disk_io_prev.write_bytes) / 1048576 / dt if dt>0 else 0
        nio = psutil.net_io_counters()
        smb = (nio.bytes_sent - net_io_prev.bytes_sent) / 1048576 / dt if dt>0 else 0
        rnmb = (nio.bytes_recv - net_io_prev.bytes_recv) / 1048576 / dt if dt>0 else 0
        with open(OUTPUT_FILE,"a",newline="") as f:
            csv.writer(f).writerow([ts,cpu,cores,round(mem.total/1073741824,2),round(mem.used/1073741824,2),mem.percent,round(rmb,2),round(wmb,2),round(smb,2),round(rnmb,2),psutil.disk_usage("/").percent,int(time.time()-psutil.boot_time())])
        disk_io_prev, net_io_prev, timestamp_prev = dio, nio, now
        if (sum(1 for _ in open(OUTPUT_FILE))-1) % 60 == 0:
            print(f"[{ts}] {{sum(1 for _ in open(OUTPUT_FILE))-1}} recs | CPU:{cpu}% MEM:{mem.percent}%")
        time.sleep(INTERVAL)
except KeyboardInterrupt:
    print(f"Stopped. {sum(1 for _ in open(OUTPUT_FILE))-1} recs")
