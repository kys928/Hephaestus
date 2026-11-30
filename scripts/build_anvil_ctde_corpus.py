"""Generate scenario corpus outside source control; print measured EDA."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from hephaestus.research.anvil_scenarios import generate,materialize,summarize
from hephaestus.schemas.anvil_ctde import canonical

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[materialize(spec) for spec in generate()]
    assert len({r["scenario_id"] for r in rows})==len(rows)
    manifest={}
    for split in ("train","development"):
        selected=[r for r in rows if r["split"]==split]
        # Private critic file must never be mounted into an actor process.
        for kind in ("actors","critic"):
            path=args.output/f"{split}-{kind}.jsonl"
            key="actor_start" if kind=="actors" else "critic"
            with path.open("xb") as f:
                for r in selected:
                    f.write(canonical({"scenario_id":r["scenario_id"],key:r[key]})+b"\n")
            manifest[path.name]={"rows":len(selected),"bytes":path.stat().st_size,"sha256":sha256(path.read_bytes()).hexdigest()}
    eda=summarize(rows)
    (args.output/"eda.json").write_bytes(canonical(eda)+b"\n")
    (args.output/"manifest.json").write_bytes(canonical({"schema":"anvil.scenario-corpus.v1","seed":271828,"files":manifest,
        "eda_sha256":sha256((args.output/"eda.json").read_bytes()).hexdigest(),"protected_final_holdout":False,
        "generated_specialist_trajectories":0})+b"\n")
    print("ANVIL_CTDE_CORPUS_MANIFEST="+json.dumps(manifest,sort_keys=True),flush=True)
    print("ANVIL_CTDE_EDA="+json.dumps(eda,sort_keys=True),flush=True)

if __name__=="__main__": main()
