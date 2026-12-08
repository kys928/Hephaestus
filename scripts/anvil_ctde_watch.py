"""Small, read-only terminal dashboard for the current Anvil qualification.

Run on the Pod or against the off-Pod telemetry.jsonl artifact. No credentials,
network commands, writes, or model process changes.
"""
import argparse,json,time,sys
from datetime import datetime,timezone
from pathlib import Path
from collections import deque

DEFAULT=Path("/tmp/anvil-private-gateway/telemetry.jsonl")
GIB=1024**3

def render(latest,ranks,recent,first,rate,clock=None):
    now=time.time()*1000 if clock is None else clock
    lines=["ANVIL | LIVE PROCESS OVERVIEW (read-only)","UTC "+datetime.fromtimestamp(now/1000,timezone.utc).strftime("%H:%M:%S")]
    if first is not None:
        elapsed=max(0,(now-first)/1000)
        lines.append(f"Elapsed since first gateway event: {elapsed:.0f}s"+(f" | estimated compute: ${elapsed*rate/3600:.3f}" if rate is not None else ""))
    if latest:
        age=max(0,(now-latest["ts_ms"])/1000)
        lines.append(f"Heartbeat age: {age:.1f}s"+(" | STALE" if age>5 else ""))
        cpu=latest["cpu_percent"];cpus=latest["cpu_count"]
        lines.append(f"CPU (visible host): {cpu if cpu is not None else 'n/a'}% | affinity: {cpus} cores")
        lines.append(f"RAM (visible host): {latest['memory_used_bytes']/GIB:.1f}/{latest['memory_total_bytes']/GIB:.1f} GiB | scratch free: {latest['disk_free_bytes']/GIB:.1f} GiB")
        for idx,util,used,total,temp in latest["gpus"]:
            lines.append(f"GPU {idx}: {util if util is not None else 'n/a'}% | VRAM {used if used is not None else 'n/a'}/{total if total is not None else 'n/a'} MiB | {temp if temp is not None else 'n/a'} C")
        if not latest["gpus"]:lines.append("GPU metrics unavailable")
    else:lines.append("Waiting for hardware samples")
    for rank in (-1,0,1):
        row=ranks.get(rank)
        label="Gateway" if rank==-1 else f"Rank {rank}"
        if not row:
            lines.append(label+": awaiting events");continue
        age=max(0,(now-row["ts_ms"])/1000)
        stage=row.get("stage",row.get("reason",row["kind"]))
        more=""
        if row["kind"]=="cache":
            more=f" | {row['done']/GIB:.2f}/{row['total']/GIB:.2f} GiB | {row['files']}/{row['total_files']} files | {row['workers']} workers | {row['bytes_per_second']/1024**2:.1f} MiB/s"
        elif row["kind"]=="progress":more=f" | {row['done']}/{row['total']}"
        elif row["kind"]=="process_exit":more=f" | exit {row['returncode']}"
        lines.append(f"{label}: {stage}{more} | last event {age:.1f}s ago")
    lines.append("Recent events:")
    for row in recent:
        stamp=datetime.fromtimestamp(row["ts_ms"]/1000,timezone.utc).strftime("%H:%M:%S")
        detail=row.get("stage",row.get("reason",row.get("frame",row["kind"])))
        lines.append(f" {stamp} rank {row['rank']:2} {detail}")
    return "\n".join(lines)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path",type=Path,default=DEFAULT)
    parser.add_argument("--rate",type=float,help="quoted hourly rate for an estimated cost")
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    cursor=0;latest=None;ranks={};recent=deque(maxlen=8);first=None
    while True:
        try:
            with args.path.open("rb") as stream:
                stream.seek(cursor)
                for raw in stream:
                    if not raw.endswith(b"\n"):break
                    try:row=json.loads(raw)
                    except ValueError:break
                    cursor+=len(raw);first=row["ts_ms"] if first is None else min(first,row["ts_ms"])
                    if row["kind"]=="metrics":latest=row
                    else:
                        if row["kind"]!="frame":ranks[row["rank"]]=row
                        if row["kind"] not in ("progress","cache"):recent.append(row)
        except FileNotFoundError:pass
        view=render(latest,ranks,recent,first,args.rate)
        if sys.stdout.isatty() and not args.once:print("\033[2J\033[H"+view,flush=True)
        else:print(view,flush=True)
        if args.once:return
        time.sleep(1)
if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:pass
