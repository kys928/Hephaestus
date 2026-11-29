"""Real local TLS exchange; no provider allocation or model inference."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import os,subprocess,sys,time,ssl
from urllib.error import URLError,HTTPError

import pytest
from hephaestus.providers.runpod.anvil_live_transport import (
    DirectAnvilGatewayClient,direct_endpoint,new_session_tls,
)

def test_v2_exact_tcp_mapping():
    pod={"runtime":{"ports":[{"private":8787,"public":43210,"ip":"8.8.8.8","type":"tcp"}]}}
    assert direct_endpoint(pod)=="https://8.8.8.8:43210"
    for row in ({"private":8787,"public":43210,"ip":"100.65.0.1","type":"tcp"},
                {"private":8787,"public":43210,"ip":"8.8.8.8","type":"http"},
                {"private":8787,"public":None,"ip":"8.8.8.8","type":"tcp"}):
        with pytest.raises(ConnectionRefusedError):
            direct_endpoint({"runtime":{"ports":[row]}})

def test_real_session_tls_and_authentication(monkeypatch,tmp_path):
    pytest.importorskip("cryptography")
    import importlib.util
    from threading import Thread
    from hephaestus.providers.runpod import anvil_live_transport as transport
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location("tls_gateway_fixture",root/"scripts/anvil_live_pod_gateway.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    deadline=datetime.now(timezone.utc)+timedelta(seconds=15)
    cert,env=new_session_tls(deadline)
    for k,v in env.items():monkeypatch.setenv(k,v)
    # Bind an ephemeral local port instead of the fixed production port.
    real_server=mod.ThreadingHTTPServer
    server=real_server(("127.0.0.1",0),mod.BaseHTTPRequestHandler)
    port=server.server_address[1];server.server_close()
    monkeypatch.setattr(mod,"ThreadingHTTPServer",lambda addr,handler:real_server(("127.0.0.1",port),handler))
    monkeypatch.setattr(transport,"direct_endpoint",lambda _:f"https://127.0.0.1:{port}")
    token="a"*64
    gateway=mod.Gateway(tmp_path/"gateway",token,deadline,lambda n,raw:{"executed":n})
    thread=Thread(target=mod.serve,args=(gateway,),daemon=True);thread.start()
    client=DirectAnvilGatewayClient("fixture123",token,deadline,cert,lambda:{})
    try:
        for i in range(50):
            try:
                assert client.request("/health")=={"status":"ready"}
                break
            except (URLError,ConnectionRefusedError):
                time.sleep(.1)
        else: pytest.fail("TLS gateway never ready")
        wrong_cert,_=new_session_tls(deadline)
        wrong=DirectAnvilGatewayClient("fixture123",token,deadline,wrong_cert,lambda:{})
        with pytest.raises(URLError):wrong.request("/health")
        denied=DirectAnvilGatewayClient("fixture123","b"*64,deadline,cert,lambda:{})
        with pytest.raises(HTTPError) as e:denied.request("/health")
        assert e.value.code==403
        assert client.execute("setup",b"fixture")=={"executed":"setup"}
        with pytest.raises(HTTPError) as e:client.request("/execute/setup",b"fixture")
        assert e.value.code==409
    finally:
        gateway.deadline=datetime.now(timezone.utc)
        thread.join(3)
    assert not thread.is_alive()
