"""Read-only anonymous GHCR admission of an exact OCI index or image manifest."""
from hashlib import sha256
import json,re
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import dedicated_image

INDEX_TYPES={"application/vnd.oci.image.index.v1+json","application/vnd.docker.distribution.manifest.list.v2+json"}
IMAGE_TYPES={"application/vnd.oci.image.manifest.v1+json","application/vnd.docker.distribution.manifest.v2+json"}
ACCEPT=", ".join(sorted(INDEX_TYPES|IMAGE_TYPES))

def resolve_manifest(expected,fetch):
    """Verify index and selected Linux AMD64 child bytes; never follow mutable tags."""
    def read(ref,descriptor=None):
        if not isinstance(ref,str) or not re.fullmatch(r"sha256:[a-f0-9]{64}",ref):
            raise PermissionError("invalid registry digest")
        raw=fetch(ref)
        if len(raw)>1048576 or "sha256:"+sha256(raw).hexdigest()!=ref:
            raise PermissionError("anonymous registry manifest differs")
        doc=json.loads(raw)
        if not isinstance(doc,dict) or doc.get("schemaVersion")!=2:
            raise PermissionError("invalid registry manifest schema")
        if descriptor is not None and (descriptor.get("size")!=len(raw) or descriptor.get("mediaType")!=doc.get("mediaType")):
            raise PermissionError("child manifest descriptor differs")
        return doc
    doc=read(expected);selected=expected;index=None
    if doc.get("mediaType") in INDEX_TYPES:
        children=[r for r in doc.get("manifests",[]) if r.get("platform",{}).get("os")=="linux"
                  and r.get("platform",{}).get("architecture")=="amd64"]
        if len(children)!=1:raise PermissionError("unique Linux AMD64 image required")
        child=children[0]
        if child.get("mediaType") not in IMAGE_TYPES:raise PermissionError("invalid AMD64 image type")
        selected=child["digest"];index=expected;doc=read(selected,child)
    if doc.get("mediaType") not in IMAGE_TYPES or not doc.get("layers") or not doc.get("config"):
        raise PermissionError("expected image manifest")
    for item in [doc["config"],*doc["layers"]]:
        if not re.fullmatch(r"sha256:[a-f0-9]{64}",item.get("digest","")) or type(item.get("size")) is not int or item["size"]<=0:
            raise PermissionError("invalid image layer descriptor")
    return {"index_digest":index,"amd64_manifest_digest":selected,"layers":len(doc["layers"]),
            "compressed_layer_bytes":sum(x["size"] for x in doc["layers"])}

def verify_public_image(image):
    if not dedicated_image(image):raise PermissionError("digest-pinned Anvil image required")
    repository="kys928/hephaestus-anvil-runtime";expected=image.rsplit("@",1)[1]
    query=urlencode({"service":"ghcr.io","scope":"repository:"+repository+":pull"})
    with urlopen("https://ghcr.io/token?"+query,timeout=10) as stream:raw=stream.read(32769)
    if len(raw)>32768:raise ValueError("registry token response too large")
    token=json.loads(raw)["token"]
    def fetch(ref):
        request=Request("https://ghcr.io/v2/"+repository+"/manifests/"+ref,headers={
            "Authorization":"Bearer "+token,"Accept":ACCEPT})
        with urlopen(request,timeout=15) as stream:return stream.read(1048577)
    return {"image":image,"anonymous_registry_verified":True,**resolve_manifest(expected,fetch)}
