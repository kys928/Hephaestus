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
        # Separate each specialist's private observations; only the trusted
        # environment joins role views and the critic file by scenario_id.
        from hephaestus.schemas.anvil_ctde import ROLES
        for role in (*ROLES,"critic"):
            path=args.output/f"{split}-{role}.jsonl"
            with path.open("xb") as f:
                for r in selected:
                    if role=="critic": payload={"critic":r["critic"]}
                    else:
                        start=r["actor_start"]
                        payload={"observation":{"role":role,"objective":start["objective"],
                            "reported_metrics":start["public"],"visible_evidence":start["private"][role]}}
                    f.write(canonical({"scenario_id":r["scenario_id"],**payload})+b"\n")
            manifest[path.name]={"rows":len(selected),"bytes":path.stat().st_size,"sha256":sha256(path.read_bytes()).hexdigest()}
    eda=summarize(rows)
    (args.output/"eda.json").write_bytes(canonical(eda)+b"\n")
    report=["# Anvil cooperative scenario corpus EDA","","Measured target-network simulations, not specialist-generated trajectories.",""]
    for split,p in eda["partitions"].items():
        report += [f"## {split.title()}","",f"Scenarios: {p['count']}; families: {p['families']}",f"Fault cardinality: {p['fault_count']}; modes: {p['modes']}",f"Unique observations: {p['unique_actor_observations']}; target optimizer updates: {p['total_target_optimizer_updates']}",f"Median independent NLL: {p['baseline_independent_nll']['median']:.4f}; healthy median accuracy: {p['healthy_accuracy']['median']:.4f}",f"Matched repairs improving NLL: {p['repair_positive_nll_count']}/{p['matched_repairs']}","","| Intervention | Comparisons | Median NLL advantage | Positive |","|---|---:|---:|---:|"]
        for name,x in p["repair_by_type"].items():report.append(f"| {name} | {x['count']} | {x['median_delta']:.5f} | {x['positive_count']} |")
        report.append("")
    report += ["## Limits","", "All cases use generated arithmetic/conditional next-token tasks and small NumPy MLPs. Matching input tokens may recur across independently generated example identities. Development rule families and seeds are disjoint, but development is exposed, not a protected final holdout. Zero NLL effect of integrity-only repairs and matched-dose continuation is expected. Reference repairs are critic-only; they are not imitation targets. No specialist trajectory or weight update was produced."]
    (args.output/"EDA.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    (args.output/"manifest.json").write_bytes(canonical({"schema":"anvil.scenario-corpus.v1","seed":271828,"files":manifest,
        "eda_sha256":sha256((args.output/"eda.json").read_bytes()).hexdigest(),"protected_final_holdout":False,
        "generated_specialist_trajectories":0})+b"\n")
    print("ANVIL_CTDE_CORPUS_MANIFEST="+json.dumps(manifest,sort_keys=True),flush=True)
    print("ANVIL_CTDE_EDA="+json.dumps(eda,sort_keys=True),flush=True)

if __name__=="__main__": main()
