"""Read-only anonymous GHCR admission for the exact dedicated runtime digest."""
from hashlib import sha256
import json
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import dedicated_image

def verify_public_image(image):
    if not dedicated_image(image):raise PermissionError("digest-pinned Anvil image required")
    repository="kys928/hephaestus-anvil-runtime";expected=image.rsplit("@",1)[1]
    query=urlencode({"service":"ghcr.io","scope":"repository:"+repository+":pull"})
    with urlopen("https://ghcr.io/token?"+query,timeout=10) as stream:
        raw=stream.read(32769)
    if len(raw)>32768:raise ValueError("registry token response too large")
    token=json.loads(raw)["token"]
    request=Request("https://ghcr.io/v2/"+repository+"/manifests/"+expected,headers={
        "Authorization":"Bearer "+token,
        "Accept":"application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"})
    with urlopen(request,timeout=15) as stream:raw=stream.read(1048577)
    if len(raw)>1048576 or "sha256:"+sha256(raw).hexdigest()!=expected:
        raise PermissionError("anonymous registry manifest differs")
    doc=json.loads(raw)
    if doc.get("schemaVersion")!=2 or not doc.get("layers") or not doc.get("config"):
        raise PermissionError("expected single-platform image manifest")
    return {"image":image,"anonymous_registry_verified":True,"layers":len(doc["layers"])}
