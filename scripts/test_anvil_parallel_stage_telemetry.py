"""Exercise the actual embedded worker bootstrap and report parser without a paid Pod."""
import json,os,subprocess,sys,tempfile,time,unittest,ssl
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import URLError
import anvil_parallel_stage_control as c
ROOT=Path(__file__).resolve().parents[1]
class TestStageTelemetry(unittest.TestCase):
    def test_actual_bootstrap_reports_failure_without_mount(self):
        manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
        data={r:manifest[r] for r in ("controller","evaluator","judge")}
        source=(ROOT/"scripts/anvil_parallel_base_stage.py").read_text().replace('M=json.loads(os.environ["ANVIL_STAGE_MANIFEST"])',"M="+repr(data),1)
        entry,cmd=c.cpu_isolated_gateway_launch(source.encode())
        token="a"*64
        env={k:v for k,v in os.environ.items() if k not in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","HF_TOKEN","GITHUB_TOKEN")}
        env["ANVIL_STAGE_TOKEN"]=token
        env["ANVIL_LIVE_ACTIVATION"]="a"*40
        cert,tls=c.new_session_tls(c.now()+timedelta(minutes=5));env.update(tls)
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);context.check_hostname=False;context.verify_mode=ssl.CERT_REQUIRED
        context.load_verify_locations(cadata=cert.decode("ascii"))
        with tempfile.TemporaryFile() as logs:
            p=subprocess.Popen([sys.executable,"-c"]+cmd,env=env,stdout=logs,stderr=logs)
            try:
                for _ in range(50):
                    try:
                        with urlopen(Request("https://127.0.0.1:8787/report",headers={"Authorization":"Bearer "+token}),timeout=1,context=context) as stream:
                            doc=json.load(stream)
                        if doc["status"]=="failed":break
                    except URLError:pass
                    time.sleep(.1)
                else:self.fail("actual worker never reported missing mount")
                self.assertTrue(c.valid_report(doc))
                self.assertEqual(doc["error_type"],"RuntimeError")
                logs.seek(0)
                events=[json.loads(line.split(b"=",1)[1]) for line in logs.readlines() if line.startswith(b"ANVIL_CPU_STAGE_EVENT=")]
                self.assertTrue(any(x["status"]=="failed" and c.valid_report(x) for x in events))
            finally:
                p.terminate();p.wait(timeout=5)
    def test_log_observation_independent_of_proxy(self):
        import io
        from datetime import timedelta
        from unittest.mock import Mock
        doc={"status":"failed","phase":"startup","expected_bytes":32101346632,"elapsed_seconds":2,"published_bytes":0}
        stream=io.BytesIO(b"data: "+json.dumps({"source":"container","line":"ANVIL_CPU_STAGE_EVENT="+json.dumps(doc)}).encode()+b"\n")
        stream.status=200
        opener=Mock();opener.open.return_value=stream
        with patch("urllib.request.build_opener",return_value=opener),patch.dict(os.environ,{"RUNPOD_API_KEY":"fixture"}):
            self.assertEqual(c.observe_worker_logs("fixture",c.now()+timedelta(seconds=30))["report"],doc)
        self.assertFalse(c.valid_report(dict(doc,published_bytes=-1)))
        self.assertFalse(c.completed_report(doc))
    def test_controller_requires_two_matching_terminal_receipts(self):
        from unittest.mock import Mock
        from hashlib import sha256
        r={"schema":"anvil.global-base-cache.v1","manifest_ref":"sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885","roles":["controller","evaluator","judge"],"payload_bytes":32101346632,"files":34,"all_sha256_verified":True,"index_verified":True,"prefix":"anvil-base-models-v1-8733d63099a99228"}
        doc={"status":"complete","phase":"complete","expected_bytes":32101346632,"published_bytes":32101346632,"elapsed_seconds":12,"receipt":r,"receipt_sha256":sha256(json.dumps(r,sort_keys=True,separators=(",",":")).encode()).hexdigest()}
        client=Mock();client.request.return_value=doc
        with patch.object(c,"observe_worker_logs",return_value={"report":doc,"bootstrap_failure":None}):
            self.assertEqual(c.observe_worker(client,"fixture",lambda:{},c.now()+timedelta(seconds=30))["terminal_channels"],["native","direct"])
        self.assertFalse(c.completed_report(dict(doc,receipt=dict(r,files=33))))
        client.request.return_value=dict(doc,receipt_sha256="bad")
        with patch.object(c,"observe_worker_logs",return_value={"report":doc,"bootstrap_failure":None}):
            with self.assertRaises(RuntimeError):c.observe_worker(client,"fixture",lambda:{},c.now()+timedelta(seconds=30))
if __name__=="__main__":unittest.main()
