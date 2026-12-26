"""Reproduce the exact historical CLI ABI failure and run real repaired --infer.
No model loading, no GPU, no provider."""
import importlib.util,json,os,subprocess,sys,tempfile,traceback,inspect
from pathlib import Path
from datetime import datetime,timezone,timedelta
from anvil_posthoc_eval_entry_20261226 import canonical,digest,inference_args,HANDOFF_FIXTURE_REF,infer_child
import anvil_posthoc_eval_entry_20261226 as entry
SOURCE="5044781bc0499b812d0d3f2b0ec519d4dbafcff7"
here=Path(__file__).resolve().parent
proof={"schema":"anvil.early-cuda-admission.v1","guard":{"global_open_read_write_denied":True,"proc_task_write_scope":"self_numeric_task_only","proc_task_write_mask":16386,"proc_thread_comm_verified":True},"device":{"fixture":True},"scalar_probe":True,"model_loaded":False}
with tempfile.TemporaryDirectory() as root:
    root=Path(root);staged=root/"staged";work=root/"work";pre=root/"admission";oldwork=root/"oldwork"
    for p in (staged,work,pre,oldwork):p.mkdir(mode=0o700)
    preflight=pre/"preflight.json";preflight.write_bytes(canonical(proof));ref=digest(proof)
    deadline=datetime.now(timezone.utc)+timedelta(seconds=30)
    if "--reproduce-old" in sys.argv:
        raw=subprocess.check_output(["git","show",SOURCE+":scripts/anvil_posthoc_eval_entry_20261226.py"],cwd=here.parent)
        old=root/"historical_entry.py";old.write_bytes(raw)
        spec=importlib.util.spec_from_file_location("historical_entry",old);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        try:module.infer_child(str(staged),str(oldwork),deadline,HANDOFF_FIXTURE_REF,str(preflight),ref)
        except TypeError as exc:
            last=traceback.extract_tb(exc.__traceback__)[-1]
            assert last.name=="infer_child" and 'work/"cache"' in last.line and "unsupported operand type(s) for /: 'str' and 'str'"==str(exc),(last,str(exc))
            print("HISTORICAL_INFERENCE_ABI="+json.dumps({"source":SOURCE,"function":last.name,"line":last.lineno,"exception":str(exc)}))
        else:raise AssertionError("historical TypeError not reproduced")
        env={**os.environ,"PYTHONPATH":str(here)+os.pathsep+os.environ.get("PYTHONPATH","")}
        args=inference_args(staged,oldwork,deadline,HANDOFF_FIXTURE_REF,preflight,ref)
        p=subprocess.run([sys.executable,str(old),*args],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
        assert p.returncode!=0 and "ANVIL_EVAL_EXCEPTION=TypeError" in p.stdout,p.stdout
        print("PASS: actual historical --infer subprocess reproduced paid failure before any model")
    args=inference_args(staged,work,deadline,HANDOFF_FIXTURE_REF,preflight,ref,handoff_only=True)
    p=subprocess.run([sys.executable,str(Path(entry.__file__).resolve()),*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    receipt=json.loads((work/"handoff-proof.json").read_bytes())
    assert receipt["typed_paths_verified"] and receipt["env_paths_verified"] and receipt["staged_empty"] and not receipt["model_loaded"]
    assert receipt["preflight_ref"]==ref and "ANVIL_EVAL_HANDOFF_RECEIPT="+digest(receipt) in p.stdout
    assert not list(staged.iterdir())
    print("PASS: actual repaired --infer entry receives strings, normalizes paths, uses real proof and writes validated handoff before any stage")

# Check the actual baked runtime signatures used by the unmodified inference
# worker, without instantiating or loading real actors.
from anvil_posthoc_split_worker_20261226 import infer,SequentialSpecialists,SequentialRuntime,LocalAdapterSource,run_frozen
from hephaestus.production.anvil_ctde import load_certified_actor
inspect.signature(infer).bind(Path("/fixture/staged"),Path("/fixture/work"),datetime.now(timezone.utc),HANDOFF_FIXTURE_REF,lambda row:True)
inspect.signature(SequentialSpecialists).bind(registry_ref="fixture",adapter_source=None,bucket="local-verified-adapters",adapter_cache=Path("/fixture/cache"),hf_cache={},checkpoint_root=Path("/fixture/weights"),verify_snapshot=lambda *x:True,checkpoint_verifier=lambda x:{})
inspect.signature(SequentialRuntime).bind(Path("/fixture/weights"),load_actor=lambda *x:None,execution_ref=HANDOFF_FIXTURE_REF,checkpoint_verifier=lambda x:{})
inspect.signature(LocalAdapterSource).bind(Path("/fixture/archives"),None,{})
inspect.signature(run_frozen).bind({},b"",lambda *x:None,lambda *x:True,lambda row:True,maximum_rows=2)
inspect.signature(load_certified_actor).bind("judge",registry_ref="fixture",adapter_source=None,bucket="fixture",adapter_cache=Path("/fixture/cache"),hf_cache=Path("/fixture/base"),device="cuda:0",update_mode="full",reference_device=None)
print("PASS: actual baked inference, specialists, runtime, local adapter, actor loader and frozen evaluator call signatures")
