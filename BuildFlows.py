from scapy.all import rdpcap, IP, TCP, UDP
import pandas as pd
from collections import defaultdict
import numpy as np
from tqdm import tqdm

PCAP_PATH = "youtube_1.pcap"
LABEL = "streaming"   # <-- change per file

# -------- Flow key helper --------
def get_flow_key(pkt):
    if TCP in pkt:
        proto = "TCP"
        sport = pkt[TCP].sport
        dport = pkt[TCP].dport
    elif UDP in pkt:
        proto = "UDP"
        sport = pkt[UDP].sport
        dport = pkt[UDP].dport
    else:
        return None

    src = pkt[IP].src
    dst = pkt[IP].dst

    # Bidirectional normalization
    key = tuple(sorted([
        (src, sport),
        (dst, dport)
    ])) + (proto,)

    return key


# -------- Load packets --------
print("Loading PCAP...")
packets = rdpcap(PCAP_PATH)

flows = defaultdict(list)

print("Grouping packets into flows...")
for pkt in tqdm(packets):
    if IP not in pkt:
        continue

    key = get_flow_key(pkt)
    if key is None:
        continue

    flows[key].append({
        "time": pkt.time,
        "len": len(pkt)
    })

print(f"Total flows: {len(flows)}")

# -------- Feature extraction --------
rows = []

print("Extracting flow features...")
for key, pkts in flows.items():
    if len(pkts) < 5:
        continue  # remove tiny flows (noise)

    times = np.array([float(p["time"]) for p in pkts])
    sizes = np.array([int(p["len"]) for p in pkts])


    duration = times.max() - times.min()
    inter_arrivals = np.diff(np.sort(times)) if len(times) > 1 else [0]

    row = {
        "packet_count": len(pkts),
        "total_bytes": sizes.sum(),
        "mean_pkt_size": sizes.mean(),
        "std_pkt_size": sizes.std(),
        "min_pkt_size": sizes.min(),
        "max_pkt_size": sizes.max(),
        "flow_duration": duration,
        "mean_iat": np.mean(inter_arrivals) if len(inter_arrivals) > 0 else 0,
        "std_iat": np.std(inter_arrivals) if len(inter_arrivals) > 0 else 0,
        "label": LABEL
    }

    rows.append(row)

df = pd.DataFrame(rows)

out_file = PCAP_PATH.replace(".pcap", "_flows.csv")
df.to_csv(out_file, index=False)

print(f"\n✅ Saved: {out_file}")
print(df.head())
