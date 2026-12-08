"""Offline fixtures: no provider credentials or allocation."""
import contextlib, hashlib, io, os, pathlib, sys, tempfile, time, unittest
from unittest.mock import Mock, patch
os.environ.update(GITHUB_RUN_ID="fixture",GITHUB_RUN_ATTEMPT="1",RUNPOD_API_KEY="fixture",RUNPOD_NETWORK_VOLUME_ID="fixture",RUNPOD_S3_ENDPOINT_URL="https://s3api-fixture.runpod.io")
import bounded_native_diagnostic as d

def local_exec(pid,cmd,deadline,phase=""):
    out=io.StringIO()
    with patch.object(sys,"argv",["-c",*cmd[3:]]),contextlib.redirect_stdout(out):
        try:exec(compile(cmd[2],"<worker-fixture>","exec"),{"__name__":"__main__"})
        except SystemExit as exc:raise RuntimeError("worker_exec_failed") from exc
    return out.getvalue().strip()

class Response(io.BytesIO):
    status=200

class TransferTests(unittest.TestCase):
    def stage(self,data,download):
        with tempfile.TemporaryDirectory() as root:
            target=pathlib.Path(root)/"stage"
            client=Mock()
            client.generate_presigned_url.return_value="https://s3api-fixture.runpod.io/fixture/object?test=dummy"
            opener=Mock()
            opener.open.return_value=Response(download)
            with patch.object(d,"payload_size",len(data)),patch.object(d,"payload_sha",hashlib.sha256(data).hexdigest()),patch.object(d,"exec_in",side_effect=local_exec),patch("urllib.request.build_opener",return_value=opener):
                d.stage_private_payload("fixture",client,str(target),time.monotonic()+60)
                self.assertEqual((target/"payload.tar.gz").read_bytes(),data)
            client.generate_presigned_url.assert_called_once_with("get_object",Params={"Bucket":"fixture","Key":d.payload_key},ExpiresIn=120)
    def test_exact_payload(self):
        self.stage(b"synthetic fixture",b"synthetic fixture")
    def test_corrupt_payload_rejected(self):
        with self.assertRaises(RuntimeError):self.stage(b"expected",b"altered!")
    def test_wrong_origin_rejected_without_exec(self):
        client=Mock()
        client.generate_presigned_url.return_value="https://invalid.example/path"
        with patch.object(d,"exec_in") as e:
            with self.assertRaisesRegex(RuntimeError,"invalid_scoped_download"):d.stage_private_payload("fixture",client,"/unused",time.monotonic()+60)
            e.assert_not_called()
    def test_stage_script(self):
        with tempfile.TemporaryDirectory() as root,patch.object(d,"exec_in",side_effect=local_exec):
            source="echo fixture\n"*400
            got=d.stage_worker("fixture",root,source,time.monotonic()+60)
            self.assertEqual(got,hashlib.sha256(source.encode()).hexdigest())
            self.assertEqual((pathlib.Path(root)/"worker.sh").read_text(),source)
            with self.assertRaises(FileExistsError):d.stage_worker("fixture",root,source,time.monotonic()+60)
    def test_429_bounded_backoff(self):
        ok={"stdout":"verified","exitCode":0,"truncated":False,"timedOut":False}
        with patch.object(d,"call",side_effect=[d.RateLimited(15),ok]) as c,patch.object(d.time,"sleep") as s:
            self.assertEqual(d.exec_in("fixture",["python","-c","pass"],time.monotonic()+120),"verified")
            self.assertEqual(c.call_count,2);s.assert_called_once_with(15)
    def test_422_no_retry(self):
        with patch.object(d,"call",side_effect=RuntimeError("provider_http_422")) as c,patch.object(d.time,"sleep") as s:
            with self.assertRaisesRegex(RuntimeError,"provider_http_422"):d.exec_in("fixture",["python","-c","pass"],time.monotonic()+120)
            c.assert_called_once();s.assert_not_called()
    def test_429_deadline_no_retry(self):
        with patch.object(d,"call",side_effect=d.RateLimited(15)) as c,patch.object(d.time,"sleep") as s:
            with self.assertRaisesRegex(RuntimeError,"provider_http_429"):d.exec_in("fixture",["python","-c","pass"],time.monotonic()+40)
            c.assert_called_once();s.assert_not_called()

if __name__=="__main__":unittest.main(verbosity=2)
