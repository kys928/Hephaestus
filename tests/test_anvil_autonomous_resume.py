"""CPU qualification of the exact one-shot recovery boundary; no provider I/O."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import BytesIO
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.request import build_opener, HTTPSHandler, ProxyHandler, Request
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import anvil_resume_scope as s
import anvil_resume_worker_gateway as g

NOW=datetime(2026,12,19,18,tzinfo=timezone.utc)
POD="fixturepod123"
MARKER="a"*40
RATE=Decimal("2.78")
LAUNCHER=ROOT/"scripts/anvil_ctde_manual_train.py"
DEADLINE=NOW+timedelta(seconds=s.LEASE-s.CLEANUP)

def rehash(packet):
    doc=packet["result"]["evidence"]["document"]
    packet["result"]["evidence"].update(sha256=s.digest(doc),bytes=len(s.canonical(doc)))
    return packet

REGION="EUR-IS-1"

def packet_fixture(plan=None,rate=RATE,region=REGION):
    plan=plan or s.expected_worker_plan(LAUNCHER,POD,DEADLINE)
    refs={role:s.EXISTING.get(role,s.digest(role)) for role in s.ROLES}
    rows={}
    receipts={}
    result_rows={}
    for role,ref in refs.items():
        rr={"role":role,"optimizer_updates":1,"changed_parameters":42,
            "training_runtime_ref":s.RUNTIME,"optimizer_profile_ref":s.OPTIMIZER,
            "role_replay_manifest_ref":plan["replay_refs"][role],"promotion_authorized":False}
        receipt={"schema":"anvil.ctde-role-update.v1","receipt":rr,
                 "checkpoint":{"policy_ref":ref,"cold_reload_verified":True}}
        receipts[role]=receipt
        rref=s.digest(receipt)
        rows[role]={"checkpoint_ref":ref,"receipt_ref":rref,"cold_reload_verified":True,
                    "changed_parameters":42,"peak_cuda_allocated_bytes":100}
        result_rows[role]={"policy_ref":ref,"receipt_ref":rref}
    credits={}
    for role in s.ROLES:
        credit={"anchor":role,"opportunity_protocol_ref":s.OPPORTUNITY,
                "alternatives":[{}],"scripted_prefix":{"scripted_actor_credit":False}}
        credits[s.digest(credit)]=credit
    result={"schema":"anvil.ctde-epoch-result.v1","epoch":0,"roles":result_rows,
            "actual_actor_optimizer_updates":5,"production_promotion_authorized":False}
    result_ref=s.digest(result)
    result["result_ref"]=result_ref
    frontier={"current":refs,"result_ref":result_ref}
    frontier_ref=s.digest(frontier)
    doc={"schema":"anvil.ctde-disposable-evidence.v1","result":result,"frontier_ref":frontier_ref,
         "frontier":frontier,"role_update_receipts":receipts,"credit_records":credits,
         "scientific_claim":False,"opportunity_protocol_ref":s.OPPORTUNITY}
    packet={"scope":{"activation":s.RECOVERY,"pod_id":plan["pod_id"],"deadline":plan["deadline"],
                     "region_operator_declared":region,"rate_operator_declared":str(rate),
                     "max_usd":"6","max_persistent_bytes":s.MAX_EXPORT,"plan_ref":s.digest(plan)},
            "result":{"schema":"anvil.ctde-sequential-real-result.v1","pod_id":plan["pod_id"],
                      "plan_ref":s.digest(plan),"gpu":s.GPU,"seed":plan["campaign"]["seed"],
                      "vram_bytes":101975851008,"rounds":1,"result_refs":[result_ref],
                      "roles":rows,"production_promotion_authorized":False,
                      "disposable":False,"weights_retained":True,"optimizer_retained":True,
                      "evidence":{"document":doc},"export":{"frontier_ref":frontier_ref,
                       "readback_verified":True,"population_export_ref":s.digest("export"),
                       "total_bytes":300_000_000_000,"destination":"/workspace-global/anvil-ctde-population-exports-v1/"+s.RECOVERY}}}
    return rehash(packet)


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.plan=s.expected_worker_plan(LAUNCHER,POD,DEADLINE)
        self.account=SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("8"),already_spending_usd_per_hour=Decimal(".04"))
        self.quote=SimpleNamespace(gpu_id=s.GPU,datacenter_id=REGION,cloud="SECURE",
                                gpu_memory_gb=96,price_usd_per_hour=Decimal("2.69"))

    def test_exact_frozen_worker_plan_and_gateway_match(self):
        self.assertEqual(self.plan["campaign"]["campaign_id"],"ctde-manual-fp32-training-20261213-01")
        self.assertEqual(self.plan["pod_id"],POD)
        self.assertTrue(self.plan["manual_operator"] and self.plan["resume"])
        self.assertEqual((g.SOURCE,g.MANIFEST_HASH,g.RECOVERY),(s.SOURCE,s.MANIFEST_HASH,s.RECOVERY))
        self.assertEqual(g.command(DEADLINE,RATE,REGION),[sys.executable,"-u","-c",g.REGION_NEUTRAL_LAUNCHER,"--run","--resume","--retain","--recovery-id",s.RECOVERY,
                              "--deadline",DEADLINE.isoformat(),"--rate-usd","2.78","--max-usd","6","--region",REGION])

    def test_region_scope_and_legacy_allocation_key(self):
        old=deepcopy(s.SCOPE)
        for key in ("placement_policy","excluded_regions","journal_region","allocation_ref"): old.pop(key)
        old["region"]="EU-CZ-1"
        old["lease_seconds"]=7200  # original one-use key survives shorter lease
        self.assertEqual(s.digest(old),s.ALLOCATION_REF)
        self.assertNotEqual(s.PLAN_REF,s.ALLOCATION_REF)
        self.assertEqual(s.EXCLUDED_REGIONS,g.EXCLUDED_REGIONS)
        for region in ("EUR-IS-1","US-KS-2","AP-JP-1"):
            self.assertEqual(g.command(DEADLINE,RATE,region)[-1],region)
        with self.assertRaises(PermissionError): g.command(DEADLINE,RATE,"EU-CZ-1")
        with self.assertRaises(PermissionError):
            s.validate_receipt(packet_fixture(self.plan),plan=self.plan,rate=RATE,region="EUR-IS-2")

    def test_funding_and_quote(self):
        self.assertEqual(s.admit_quote(self.account,self.quote,True,region=REGION),RATE)
        with patch.object(self.account,"credit_balance_usd",Decimal("5")):
            self.assertEqual(s.admit_quote(self.account,self.quote,True,region=REGION),RATE)
        self.assertEqual(s.LEASE,6000)
        for obj,key,value in ((self.account,"credit_balance_usd",Decimal("-1")),
                              (self.account,"credit_balance_usd",Decimal("4")),
                              (self.account,"credit_balance_usd",Decimal("NaN")),
                              (self.account,"autopay_enabled",True),
                              (self.account,"already_spending_usd_per_hour",Decimal("5")),
                              (self.quote,"price_usd_per_hour",Decimal("2.72")),
                              (self.quote,"price_usd_per_hour",Decimal("NaN")),
                              (self.quote,"gpu_memory_gb",80),(self.quote,"gpu_id","other"),
                              (self.quote,"cloud","COMMUNITY"),(self.quote,"datacenter_id","other")):
            with self.subTest(key=key,value=value), patch.object(obj,key,value), self.assertRaises(PermissionError):
                s.admit_quote(self.account,self.quote,True,region=REGION)
        with self.assertRaises(PermissionError): s.admit_quote(self.account,self.quote,False,region=REGION)

    def test_exact_activation_fence(self):
        env={"GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/"+s.BRANCH,
             "GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1","GITHUB_ACTOR":"kys928","GITHUB_SHA":MARKER}
        doc={"schema":"anvil.autonomous-resume-activation.v1","scope":deepcopy(s.SCOPE),"scope_ref":s.PLAN_REF,
             "activation_authorized":True,"qualified_source":"b"*40,"qualification_run_id":123}
        s.validate_activation(doc,env)
        for key in env:
            with self.subTest(key=key),self.assertRaises(PermissionError): s.validate_activation(doc,{**env,key:"other"})
        for key in s.SCOPE:
            changed=deepcopy(doc);changed["scope"][key]="other"
            with self.subTest(scope=key),self.assertRaises(PermissionError): s.validate_activation(changed,env)
        with self.assertRaises(PermissionError): s.validate_activation({**doc,"activation_authorized":False},env)
        self.assertEqual(s.PLAN_REF,s.digest(s.SCOPE))

    def test_watchdog_window(self):
        self.assertEqual(s.worker_deadline(NOW,NOW),(DEADLINE,NOW+timedelta(seconds=s.LEASE)))
        for delta in (-1,301,7199):
            with self.assertRaises(PermissionError): s.worker_deadline(NOW,NOW+timedelta(seconds=delta))

    def test_receipt_positive(self):
        result=s.validate_receipt(packet_fixture(self.plan),plan=self.plan,rate=RATE,region=REGION)
        self.assertEqual({r:result["role_refs"][r] for r in s.EXISTING},s.EXISTING)
        self.assertEqual(len(result["role_refs"]),5)

    def test_receipt_rejects_mutated_scope_and_results(self):
        for key,value in (("activation","x"),("pod_id","x"),("plan_ref","x"),("deadline","x"),
                          ("region_operator_declared","x"),("rate_operator_declared","2.80"),
                          ("max_usd","7"),("max_persistent_bytes",s.MAX_EXPORT+1)):
            packet=packet_fixture(self.plan);packet["scope"][key]=value
            with self.subTest(scope=key),self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)
        for key,value in (("rounds",2),("production_promotion_authorized",True),("optimizer_retained",False),
                          ("weights_retained",False),("disposable",True),("gpu","wrong"),("vram_bytes",80_000_000_000)):
            packet=packet_fixture(self.plan);packet["result"][key]=value
            with self.subTest(result=key),self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)
        for role in s.ROLES:
            for field,value in (("cold_reload_verified",False),("changed_parameters",0),("receipt_ref",s.digest("fake"))):
                packet=packet_fixture(self.plan);packet["result"]["roles"][role][field]=value
                with self.subTest(role=role,field=field),self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)
        for role in s.EXISTING:
            packet=packet_fixture(self.plan);packet["result"]["roles"][role]["checkpoint_ref"]=s.digest("other")
            with self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)
        for field,value in (("destination","/other"),("readback_verified",False),("total_bytes",s.MAX_EXPORT+1)):
            packet=packet_fixture(self.plan);packet["result"]["export"][field]=value
            with self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)

    def test_evidence_tampering_and_incomplete_cooperative_gate(self):
        packet=packet_fixture(self.plan);packet["result"]["evidence"]["sha256"]=s.digest("fake")
        with self.assertRaises(PermissionError): s.validate_receipt(packet,plan=self.plan,rate=RATE,region=REGION)
        packet=packet_fixture(self.plan);doc=packet["result"]["evidence"]["document"];doc["scientific_claim"]=True
        with self.assertRaises(PermissionError): s.validate_receipt(rehash(packet),plan=self.plan,rate=RATE,region=REGION)
        packet=packet_fixture(self.plan);doc=packet["result"]["evidence"]["document"];doc["result"]["actual_actor_optimizer_updates"]=4
        with self.assertRaises(PermissionError): s.validate_receipt(rehash(packet),plan=self.plan,rate=RATE,region=REGION)

class Proc:
    def __init__(self,data,code=0):
        self.stdout=BytesIO(data);self.code=code;self.done=False;self.killed=False
    def wait(self,timeout=None): self.done=True;return self.code
    def poll(self): return self.code if self.done else None
    def kill(self): self.killed=True;self.done=True

def worker_fixture(data,code=0):
    calls=[]
    def popen(args,**kw):
        calls.append((args,kw));return Proc(data,code)
    w=g.Worker(POD,DEADLINE,RATE,{"PATH":"/bin","ANVIL_RESUME_REGION":REGION,"RUNPOD_API_KEY":"fixture","ANVIL_RESUME_TOKEN":"fixture",
                        "ANVIL_TLS_KEY_B64":"fixture","PYTHONPATH":"fixture"},popen=popen,clock=lambda:NOW)
    return w,calls

def settle(w):
    end=time.monotonic()+3
    while w.snapshot()["state"]=="running" and time.monotonic()<end: time.sleep(.005)
    return w.snapshot()

class GatewayTests(unittest.TestCase):
    def test_single_start_exact_args_and_credentials_removed(self):
        packet=packet_fixture()
        raw=b"ANVIL_WORKER_STAGE=planner_load\nANVIL_TRAINING_ROLE_RECOVERED=judge\n"
        raw+=b"MANUAL_TRAINING_SCOPE="+s.canonical(packet["scope"])+b"\n"
        raw+=b"CTDE_SEQUENTIAL_REAL_RESULT="+s.canonical(packet["result"])+b"\n"
        w,calls=worker_fixture(raw)
        self.assertTrue(w.start());self.assertFalse(w.start())
        self.assertEqual(settle(w)["state"],"complete")
        self.assertEqual(w.packet(),packet)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0],g.command(DEADLINE,RATE,REGION))
        self.assertEqual(set(calls[0][1]["env"]),{"PATH","RUNPOD_POD_ID","PYTHONPATH"})
        self.assertEqual(w.snapshot()["recovered"],["judge"])

    def test_missing_duplicate_nonzero_and_overlong_output_fail(self):
        raw=b"MANUAL_TRAINING_SCOPE={}\n"
        for data,code in ((raw,0),(raw+raw,0),(raw+b"CTDE_SEQUENTIAL_REAL_RESULT={}\n",1),(b"a"*(g.MAX+1),0)):
            w,_=worker_fixture(data,code);self.assertTrue(w.start());self.assertEqual(settle(w)["state"],"failed")
            with self.assertRaises(PermissionError): w.packet()

    def test_expired_worker_never_runs(self):
        w,calls=worker_fixture(b"");w.clock=lambda:DEADLINE
        self.assertFalse(w.start());self.assertEqual(calls,[])

    def test_only_safe_worker_metadata_returned(self):
        w,_=worker_fixture(b"")
        w._line(b"ANVIL_MANUAL_FAILURE_DETAIL=private sensitive arbitrary text\n")
        w._line(b"ANVIL_WORKER_EXCEPTION=PermissionError:nonzero_exit\n")
        w._line(b"ANVIL_WORKER_FRAME=worker.py:42:run\n")
        w._line(b"ANVIL_WORKER_STAGE=invalid value!\n")
        self.assertNotIn("sensitive",json.dumps(w.snapshot()))
        self.assertEqual(w.snapshot()["worker_exception"],"PermissionError:nonzero_exit")
        self.assertEqual(w.snapshot()["frames"],["worker.py:42:run"])

    def test_pinned_tls_authorization_and_repeated_start(self):
        # Actual TLS listener on loopback, not a provider or GPU workload.
        with tempfile.TemporaryDirectory() as root:
            cert,key=Path(root)/"cert.pem",Path(root)/"key.pem"
            subprocess.run(["openssl","req","-x509","-newkey","rsa:2048","-nodes","-days","1",
                            "-subj","/CN=localhost","-keyout",str(key),"-out",str(cert)],
                           check=True,capture_output=True)
            w,calls=worker_fixture(b"")
            token="a"*64
            server=g.ThreadingHTTPServer(("127.0.0.1",0),g.handler(w,token))
            tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.load_cert_chain(cert,key)
            server.socket=tls.wrap_socket(server.socket,server_side=True)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                ctx=ssl.create_default_context(cafile=str(cert));ctx.check_hostname=False
                opener=build_opener(ProxyHandler({}),HTTPSHandler(context=ctx))
                url="https://127.0.0.1:"+str(server.server_port)
                def req(path,data=None,auth=token):
                    return opener.open(Request(url+path,data=data,headers={"Authorization":"Bearer "+auth}),timeout=2)
                with self.assertRaises(HTTPError) as e: req("/start",b"{}",auth="b"*64)
                self.assertEqual(e.exception.code,401);self.assertEqual(calls,[])
                with self.assertRaises(HTTPError) as e: req("/start",b'{"cmd":"other"}')
                self.assertEqual(e.exception.code,400);self.assertEqual(calls,[])
                with req("/health") as response: self.assertEqual(json.load(response),{"status":"ready"})
                with req("/start",b"{}") as response: self.assertEqual(json.load(response),{"accepted":True})
                settle(w)
                with self.assertRaises(HTTPError) as e: req("/start",b"{}")
                self.assertEqual(e.exception.code,409);self.assertEqual(len(calls),1)
            finally: server.shutdown();server.server_close();thread.join(2)

class Clock:
    def __init__(self): self.t=NOW
    def __call__(self): return self.t
    def pause(self,seconds): self.t+=timedelta(seconds=seconds)

class Box:
    def __init__(self,clock,identity,c,auto_grant=False):
        self.clock,self.identity,self.c=clock,identity,c
        self.messages={};self.intent=None;self.objects={};self.auto_grant=auto_grant
    def read_message(self,key):
        if key not in self.messages: raise FileNotFoundError(key)
        return deepcopy(self.messages[key])
    def publish_message(self,key,doc):
        if key in self.messages and self.messages[key]!=doc: raise PermissionError("immutable")
        self.messages[key]=deepcopy(doc)
        if key.startswith("slot-") and key.endswith("-grant-request") and self.auto_grant:
            self.messages[key.removesuffix("-request")]=self.c.grant_record(self.identity,doc,self.clock())
    def allocation_intent(self,plan):
        assert plan==s.ALLOCATION_REF
        return deepcopy(self.intent)
    def consume_allocation(self,plan,doc):
        assert plan==s.ALLOCATION_REF
        if self.intent is not None: raise PermissionError("already consumed")
        self.intent=deepcopy(doc)
    def retain(self,ref,artifact):
        with artifact.open(ref) as stream: self.objects[ref]=stream.read()
    def open(self,ref): return BytesIO(self.objects[ref])

class Provider:
    def __init__(self,identity,c):
        self.identity,self.c=identity,c
        self.rows={};self.creates=0;self.deletes=[];self.ambiguous=False;self.bad_scope=False
    def get_pod(self,pod):
        if pod not in self.rows: raise self.c.RunPodApiError("absent",status_code=404)
        return deepcopy(self.rows[pod])
    def list_pods(self): return [deepcopy(row) for row in self.rows.values()]
    def delete_pod(self,pod):
        self.deletes.append(pod);self.rows.pop(pod,None)
    def _create_pod(self,body,operation_id,gpu_type_ids):
        self.creates+=1
        assert operation_id==self.identity.marker and gpu_type_ids==[s.GPU]
        env={**body["env"],"HEPHAESTUS_OPERATION_ID":self.identity.operation_id,"HEPHAESTUS_REQUEST_SHA256":"e"*64}
        row={**body,"name":self.identity.name,"id":POD,"dataCenterId":REGION,"env":env,"costPerHr":"2.69"}
        if self.bad_scope: row["disk"]=700
        self.rows[POD]=row
        if self.ambiguous: raise OSError("lost create response")
        return deepcopy(row)

class Client:
    def __init__(self,plan,rate,lose_start=False,fail=False):
        self.plan,self.rate,self.lose_start,self.fail=plan,rate,lose_start,fail
        self.started=0;self.deadline=None
    def request(self,path,raw=None):
        if path=="/health": return {"status":"ready"}
        if path=="/start":
            self.started+=1
            if self.lose_start: raise OSError("lost start response")
            return {"accepted":True}
        if path=="/status":
            state="ready" if not self.started else "failed" if self.fail else "complete"
            return {"pod_id":POD,"manifest_hash":s.MANIFEST_HASH,"state":state,"stage":"planner_load",
                    "recovered":[],"persisted":[],"sealed":[],"error":None,"returncode":0 if state=="complete" else None,
                    "worker_exception":None,"frames":[]}
        if path=="/result": return packet_fixture(self.plan,self.rate)
        raise AssertionError(path)

class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import anvil_autonomous_resume as c
        cls.c=c

    def setUp(self):
        self.clock=Clock();self.identity=self.c.ResumeIdentity(MARKER)
        self.box=Box(self.clock,self.identity,self.c,auto_grant=True)
        self.ready=self.c.ready_record(self.identity,NOW,"1");self.box.publish_message("ready",self.ready)
        self.provider=Provider(self.identity,self.c);self.client=None

    def run_controller(self,**flags):
        def factory(pod,token,deadline,cert,read_provider):
            self.client=Client(s.expected_worker_plan(LAUNCHER,pod,DEADLINE),RATE,
                               lose_start=flags.get("lose_start",False),fail=flags.get("fail_worker",False))
            return self.client
        with tempfile.TemporaryDirectory() as root:
            return self.c.controller(self.identity,self.provider,self.box,Path(root),run_id="1",
              clock=self.clock,pause=self.clock.pause,watchdog=flags.get("watchdog",lambda _:NOW),
              admission=flags.get("admission",lambda *_,**__: (REGION,RATE)),
              registry=lambda _:{"amd64_manifest_digest":s.AMD64},
              schema=flags.get("schema",lambda *_:None),
              tls_factory=lambda _: (b"cert",{"ANVIL_TLS_CERT_B64":"fixture-cert","ANVIL_TLS_KEY_B64":"fixture-key"}),
              client_factory=factory,heartbeat=flags.get("heartbeat",lambda:NOW))

    def test_live_selection_uses_global_volume_not_journal_location(self):
        queried=[]
        def row(region,stock): return {"id":region,"gpuAvailability":[{"id":s.GPU,"availability":stock}]}
        def request(url,method,body):
            if "/global-volumes/" in url: return {"id":s.GLOBAL}
            region=url.split("/")[-1].split("?")[0]
            queried.append(region)
            if region=="datacenters":
                return {"dataCenters":[row("EU-CZ-1","HIGH"),row("EUR-IS-1","LOW"),row("US-KS-2","HIGH"),row("AP-JP-1","MEDIUM")]}
            return row(region,"HIGH" if region=="US-KS-2" else "LOW")
        pricing=SimpleNamespace(_request=request,
            account=lambda:SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("8"),already_spending_usd_per_hour=Decimal(".04")),
            quote_gpu=lambda *,gpu_id,datacenter_id:SimpleNamespace(gpu_id=gpu_id,datacenter_id=datacenter_id,
                cloud="SECURE",gpu_memory_gb=96,price_usd_per_hour=Decimal("2.69")))
        self.assertEqual(self.c.live_admission(self.provider,self.identity,pricing),("US-KS-2",RATE))
        self.assertEqual(queried,["datacenters"])
        queried.clear()
        self.assertEqual(self.c.live_admission(self.provider,self.identity,pricing,selected_region="US-KS-2"),("US-KS-2",RATE))
        self.assertEqual(queried,["US-KS-2"])
        for region in ("EU-CZ-1","../invalid"):
            with self.assertRaises(PermissionError):
                self.c.live_admission(self.provider,self.identity,pricing,selected_region=region)

    def test_rejection_reason_is_explicit(self):
        account=SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("4"),already_spending_usd_per_hour=Decimal(".04"))
        quote=SimpleNamespace(gpu_id=s.GPU,datacenter_id="US-KS-2",cloud="SECURE",gpu_memory_gb=96,price_usd_per_hour=Decimal("2.69"))
        with self.assertRaisesRegex(PermissionError,"prepaid_funding_insufficient"):
            s.admit_quote(account,quote,True,region="US-KS-2")
        quote.price_usd_per_hour=Decimal("3")
        with self.assertRaisesRegex(PermissionError,"rate_exceeds_approval"):
            s.admit_quote(account,quote,True,region="US-KS-2")

    def test_explicit_region_binding_and_recheck(self):
        tls={"ANVIL_TLS_CERT_B64":"fixture-cert","ANVIL_TLS_KEY_B64":"fixture-key"}
        for region in ("EUR-IS-1","US-KS-2","AP-JP-1"):
            intent,body=self.c.make_request(self.identity,self.ready,RATE,DEADLINE,NOW,"x"*64,tls,region=region)
            self.assertEqual(body["dataCenterIds"],[region])
            self.assertEqual(body["env"]["ANVIL_RESUME_REGION"],region)
            self.assertEqual(intent["plan_ref"],s.ALLOCATION_REF)
            self.assertEqual(intent["scope_ref"],s.PLAN_REF)
            with self.assertRaises(PermissionError):
                self.c.validate_intent({**intent,"region":"EU-CZ-1"},self.identity,self.ready)
        def changed(*args,selected_region=None):
            return ("EUR-IS-2" if selected_region else REGION,RATE)
        result=self.run_controller(admission=changed)
        self.assertEqual(result["failure"]["stage"],"final_admission")
        self.assertEqual(self.provider.creates,0)

    def test_precreate_stock_reselection_never_retries_create(self):
        calls=[]
        def fluctuating(*args,selected_region=None,excluded_regions=()):
            calls.append((selected_region,excluded_regions))
            if selected_region=="EU-RO-1":
                raise self.c.PlacementUnavailable("stock disappeared")
            if selected_region is not None:
                return (selected_region,RATE)
            return (REGION,RATE) if excluded_regions else ("EU-RO-1",RATE)
        result=self.run_controller(admission=fluctuating)
        self.assertIsNone(result["failure"])
        self.assertEqual(self.provider.creates,1)
        self.assertEqual(self.client.started,1)
        self.assertEqual(self.provider.deletes,[POD])
        self.assertIn((None,("EU-RO-1",)),calls)
        self.assertEqual(self.box.intent["region"],REGION)

    def test_precreate_reselection_exhaustion_cannot_consume(self):
        regions=iter(("EU-RO-1","US-KS-2","AP-JP-1","EUR-IS-2"))
        def unavailable(*args,selected_region=None,excluded_regions=()):
            if selected_region is not None:
                raise self.c.PlacementUnavailable("stock disappeared")
            return (next(regions),RATE)
        result=self.run_controller(admission=unavailable)
        self.assertEqual(result["failure"]["stage"],"final_admission")
        self.assertEqual(self.provider.creates,0)
        self.assertIsNone(self.box.intent)

    def test_transient_grant_read_is_retried_without_second_create(self):
        actual=self.box.read_message
        failures=[]
        class TemporaryStorageError(Exception):
            response={"Error":{"Code":"SlowDown"},"ResponseMetadata":{"HTTPStatusCode":503}}
        def flaky(key):
            if key=="slot-0-grant" and self.box.messages.get(key) is not None and not failures:
                failures.append(key)
                raise TemporaryStorageError()
            return actual(key)
        self.box.read_message=flaky
        result=self.run_controller()
        self.assertIsNone(result["failure"])
        self.assertEqual(failures,["slot-0-grant"])
        self.assertEqual(self.provider.creates,1)
        self.assertEqual(self.client.started,1)

    def test_denied_grant_read_fails_closed(self):
        actual=self.box.read_message
        class DeniedStorageError(Exception):
            response={"Error":{"Code":"AccessDenied"},"ResponseMetadata":{"HTTPStatusCode":403}}
        def denied(key):
            if key=="slot-0-grant" and self.box.messages.get(key) is not None:
                raise DeniedStorageError()
            return actual(key)
        self.box.read_message=denied
        result=self.run_controller()
        self.assertEqual(result["failure"]["stage"],"watchdog_create_grant")
        self.assertFalse(result["create_attempted"])
        self.assertIsNone(self.box.intent)

    def test_watchdog_candidate_refusal_reselects_before_one_create(self):
        actual=self.box.publish_message
        def publish(key,doc):
            actual(key,doc)
            if key=="slot-0-grant-request":
                self.box.messages["slot-0-grant"]=self.c.refusal_record(self.identity,doc,self.clock())
        self.box.publish_message=publish
        def admission(*args,selected_region=None,excluded_regions=()):
            if selected_region is not None: return (selected_region,RATE)
            return (REGION,RATE) if excluded_regions else ("EU-RO-1",RATE)
        result=self.run_controller(admission=admission)
        self.assertIsNone(result["failure"])
        self.assertEqual(self.provider.creates,1)
        self.assertEqual(self.box.intent["region"],REGION)
        self.assertIn("slot-1-grant",self.box.messages)
        self.assertEqual(self.provider.deletes,[POD])

    def test_watchdog_refuses_unavailable_slot_then_grants_distinct_slot(self):
        self.box.auto_grant=False
        tls={"ANVIL_TLS_CERT_B64":"fixture-cert","ANVIL_TLS_KEY_B64":"fixture-key"}
        rejected,_=self.c.make_request(self.identity,self.ready,RATE,DEADLINE,NOW,"x"*64,tls,region="EU-RO-1")
        self.box.publish_message("slot-0-grant-request",rejected)
        accepted,body=self.c.make_request(self.identity,self.ready,RATE,DEADLINE,NOW,"x"*64,tls,region=REGION)
        step=0
        def pause(seconds):
            nonlocal step
            self.clock.pause(seconds);step+=1
            if step==1:
                self.assertEqual(self.box.messages["slot-0-grant"]["accepted"],False)
                self.assertIsNone(self.box.intent)
                self.box.publish_message("slot-1-grant-request",accepted)
            if step==2:
                self.assertEqual(self.box.messages["slot-1-grant"]["intent_ref"],s.digest(accepted))
                self.box.consume_allocation(s.ALLOCATION_REF,accepted)
                self.provider._create_pod(body,self.identity.marker,[s.GPU])
                self.box.publish_message("setup-ready",{"activation":MARKER,"plan_ref":s.PLAN_REF,"pod_id":POD,
                                "manifest":s.MANIFEST_HASH,"verified_at":self.clock().isoformat()})
            if step==3:
                packet=packet_fixture();ref=s.digest(packet);self.box.objects[ref]=s.canonical(packet)
                summary=s.validate_receipt(packet,plan=s.expected_worker_plan(LAUNCHER,POD,DEADLINE),rate=RATE,region=REGION)
                self.box.publish_message("terminal-request",{"schema":"anvil.autonomous-resume-terminal.v1","activation":MARKER,
                    "plan_ref":s.PLAN_REF,"create_attempted":True,"create_acknowledged":True,"known_pod_ids":[POD],
                    "receipt_ref":ref,"summary":summary,"failure":None,"primary_cleanup_confirmed":False,"scientific_claim":False})
        def admission(*args,selected_region=None,**kwargs):
            if selected_region=="EU-RO-1":raise self.c.PlacementUnavailable("unavailable")
            return (REGION,RATE)
        report=self.c.watchdog_loop(self.identity,self.provider,self.box,self.ready,clock=self.clock,pause=pause,admission=admission)
        self.assertIsNone(report["abort"])
        self.assertTrue(report["independent_cleanup_confirmed"] and report["receipt_hash_and_contract_verified"])
        self.assertEqual(self.provider.creates,1)

    def test_complete_single_create_and_start_exact_cleanup(self):
        result=self.run_controller()
        self.assertIsNone(result["failure"]);self.assertTrue(result["primary_cleanup_confirmed"])
        self.assertEqual(self.provider.creates,1);self.assertEqual(self.client.started,1)
        self.assertEqual(self.provider.deletes,[POD]);self.assertEqual(len(result["summary"]["role_refs"]),5)
        self.assertIsNotNone(self.box.intent);self.assertIn(result["receipt_ref"],self.box.objects)

    def test_no_funds_no_watchdog_no_schema_no_grant_never_create(self):
        cases=[("no_funds",{"admission":lambda *_,**__: (_ for _ in ()).throw(PermissionError())}),
               ("invalid_watchdog",{"watchdog":lambda _:NOW-timedelta(seconds=400)}),
               ("schema_failure",{"schema":lambda *_: (_ for _ in ()).throw(ValueError())}),
               ("no_grant",{})]
        for name,flags in cases:
            self.setUp()
            if name=="no_grant": self.box.auto_grant=False
            with self.subTest(name=name):
                row=self.run_controller(**flags)
                self.assertIsNotNone(row["failure"]);self.assertEqual(self.provider.creates,0)
                self.assertIsNone(self.box.intent)

    def test_stable_consumption_blocks_second_activation(self):
        self.box.intent={"old":True}
        row=self.run_controller()
        self.assertIsNotNone(row["failure"]);self.assertEqual(self.provider.creates,0)
        self.assertEqual(self.box.intent,{"old":True})
        self.assertEqual(s.PLAN_REF,s.digest(s.SCOPE))

    def test_lost_create_ack_no_retry_exact_owned_cleanup(self):
        self.provider.ambiguous=True
        row=self.run_controller()
        self.assertEqual(self.provider.creates,1);self.assertFalse(row["create_acknowledged"])
        self.assertTrue(row["create_attempted"]);self.assertEqual(self.provider.deletes,[POD])
        self.assertIsNotNone(self.box.intent);self.assertIsNone(self.client)

    def test_wrong_allocated_scope_cannot_start(self):
        self.provider.bad_scope=True
        row=self.run_controller()
        self.assertEqual(row["failure"]["stage"],"provider_readback")
        self.assertEqual(self.provider.deletes,[POD]);self.assertIsNone(self.client)

    def test_lost_start_ack_reconciled_without_restarting(self):
        row=self.run_controller(lose_start=True)
        self.assertIsNone(row["failure"]);self.assertEqual(self.client.started,1)
        self.assertEqual(self.provider.creates,1);self.assertEqual(self.provider.deletes,[POD])

    def test_worker_failure_and_watchdog_loss_cleanup(self):
        row=self.run_controller(fail_worker=True)
        self.assertEqual(row["failure"]["stage"],"monitor");self.assertEqual(self.provider.deletes,[POD])
        self.setUp()
        row=self.run_controller(heartbeat=lambda:NOW-timedelta(seconds=1))
        self.assertEqual(row["failure"]["stage"],"start");self.assertEqual(self.client.started,0)
        self.assertEqual(self.provider.deletes,[POD])

    def test_prior_exited_is_untouched_running_blocks(self):
        prior=self.c.PRIOR[0]
        self.provider.rows[prior]={"id":prior,"name":"operator-manual","desiredStatus":"EXITED","runtime":None}
        self.c.prior_safe(self.provider,self.identity)
        self.provider.rows[prior]["desiredStatus"]="RUNNING"
        with self.assertRaises(PermissionError): self.c.prior_safe(self.provider,self.identity)
        self.assertEqual(self.provider.deletes,[])

    def test_cleanup_refuses_unowned_pod(self):
        self.provider.rows[POD]={"id":POD,"name":self.identity.name,"env":{}}
        with self.assertRaises(PermissionError): self.identity.cleanup(self.provider,pause=self.clock.pause)
        self.assertEqual(self.provider.deletes,[])

    def test_two_independent_actor_paths_and_final_readback(self):
        # Simulate controller/watchdog interleaving without any provider API.
        self.box.auto_grant=False
        tls={"ANVIL_TLS_CERT_B64":"fixture-cert","ANVIL_TLS_KEY_B64":"fixture-key"}
        intent,body=self.c.make_request(self.identity,self.ready,RATE,DEADLINE,NOW,"x"*64,tls,region=REGION)
        self.box.publish_message("slot-0-grant-request",intent)
        step=0
        def pause(seconds):
            nonlocal step
            self.clock.pause(seconds);step+=1
            if step==1:
                self.assertIn("slot-0-grant",self.box.messages)
                self.box.consume_allocation(s.ALLOCATION_REF,intent)
                self.provider._create_pod(body,self.identity.marker,[s.GPU])
                self.box.publish_message("setup-ready",{"activation":MARKER,"plan_ref":s.PLAN_REF,"pod_id":POD,
                                "manifest":s.MANIFEST_HASH,"verified_at":self.clock().isoformat()})
            if step==2:
                packet=packet_fixture();ref=s.digest(packet);self.box.objects[ref]=s.canonical(packet)
                summary=s.validate_receipt(packet,plan=s.expected_worker_plan(LAUNCHER,POD,DEADLINE),rate=RATE,region=REGION)
                self.box.publish_message("terminal-request",{"schema":"anvil.autonomous-resume-terminal.v1","activation":MARKER,
                    "plan_ref":s.PLAN_REF,"create_attempted":True,"create_acknowledged":True,"known_pod_ids":[POD],
                    "receipt_ref":ref,"summary":summary,"failure":None,"primary_cleanup_confirmed":False,"scientific_claim":False})
        report=self.c.watchdog_loop(self.identity,self.provider,self.box,self.ready,clock=self.clock,pause=pause,admission=lambda *_,**__: (REGION,RATE))
        self.assertTrue(report["independent_cleanup_confirmed"] and report["receipt_hash_and_contract_verified"])
        self.assertEqual(self.provider.deletes,[POD])

    def test_watchdog_late_acknowledgement_after_empty_cleanup(self):
        self.box.auto_grant=False
        tls={"ANVIL_TLS_CERT_B64":"fixture-cert","ANVIL_TLS_KEY_B64":"fixture-key"}
        intent,body=self.c.make_request(self.identity,self.ready,RATE,DEADLINE,NOW,"x"*64,tls,region=REGION)
        self.box.publish_message("slot-0-grant-request",intent)
        step=0
        def pause(seconds):
            nonlocal step
            self.clock.pause(seconds);step+=1
            if step==1:
                self.box.consume_allocation(s.ALLOCATION_REF,intent)
                self.box.publish_message("terminal-request",{"schema":"anvil.autonomous-resume-terminal.v1","activation":MARKER,
                    "plan_ref":s.PLAN_REF,"create_attempted":True,"create_acknowledged":False,"known_pod_ids":[],
                    "receipt_ref":None,"summary":None,"failure":{"stage":"create"},"primary_cleanup_confirmed":True,"scientific_claim":False})
            if step==4: self.provider._create_pod(body,self.identity.marker,[s.GPU])
            if step>12: self.clock.t=NOW+timedelta(seconds=s.LEASE)
        report=self.c.watchdog_loop(self.identity,self.provider,self.box,self.ready,clock=self.clock,pause=pause,admission=lambda *_,**__: (REGION,RATE))
        self.assertFalse(report["early_reconciled"]);self.assertFalse(report["receipt_hash_and_contract_verified"])
        self.assertEqual(self.provider.deletes,[POD]);self.assertTrue(report["independent_cleanup_confirmed"])

if __name__=="__main__":
    unittest.main()

