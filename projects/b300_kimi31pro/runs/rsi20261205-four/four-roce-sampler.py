import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import sleep

deadline = datetime.fromisoformat("2026-12-07T06:55:00+08:00")
rails = sorted(Path("/sys/class/infiniband").glob("mlx5_bond_[0-7]/ports/1/counters"))
if len(rails) != 8:
    raise SystemExit(f"Expected eight RoCE rails, found {len(rails)}")

writer = csv.writer(sys.stdout)
writer.writerow(("timestamp_utc", "interface", "tx_words", "rx_words", "tx_discards", "rx_errors"))
names = ("port_xmit_data", "port_rcv_data", "port_xmit_discards", "port_rcv_errors")
while (now := datetime.now(timezone.utc)) < deadline:
    for counters in rails:
        writer.writerow((now.isoformat(), counters.parents[2].name, *(
            (counters / name).read_text().strip() for name in names
        )))
    sys.stdout.flush()
    sleep(15)
