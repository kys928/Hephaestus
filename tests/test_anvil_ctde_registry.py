import json
from hashlib import sha256
import pytest
from anvil_ctde_registry import resolve_manifest

def raw(doc):return json.dumps(doc,sort_keys=True,separators=(",",":")).encode()
def digest(b):return "sha256:"+sha256(b).hexdigest()
IMAGE="application/vnd.oci.image.manifest.v1+json"
INDEX="application/vnd.oci.image.index.v1+json"
def fixture():
    child=raw({"schemaVersion":2,"mediaType":IMAGE,"config":{"digest":"sha256:"+"a"*64,"size":123},"layers":[{"digest":"sha256:"+"b"*64,"size":456}]})
    descriptor={"mediaType":IMAGE,"digest":digest(child),"size":len(child),"platform":{"os":"linux","architecture":"amd64"}}
    return child,descriptor

def test_index_selects_only_amd64_and_verifies_both():
    child,d=fixture()
    index=raw({"schemaVersion":2,"mediaType":INDEX,"manifests":[d,dict(d,platform={"os":"unknown","architecture":"unknown"})]})
    store={digest(index):index,digest(child):child}
    result=resolve_manifest(digest(index),store.__getitem__)
    assert result=={"index_digest":digest(index),"amd64_manifest_digest":digest(child),"layers":1,"compressed_layer_bytes":456}

def test_rejects_ambiguous_platform_and_modified_child():
    child,d=fixture()
    for descriptors in ([d,d],[dict(d,platform={"os":"linux","architecture":"arm64"})],[dict(d,size=len(child)+1)]):
        index=raw({"schemaVersion":2,"mediaType":INDEX,"manifests":descriptors})
        with pytest.raises(PermissionError):resolve_manifest(digest(index),{digest(index):index,digest(child):child}.__getitem__)
    index=raw({"schemaVersion":2,"mediaType":INDEX,"manifests":[d]})
    with pytest.raises(PermissionError):resolve_manifest(digest(index),{digest(index):index,digest(child):child+b" "}.__getitem__)

def test_direct_manifest_remains_supported():
    child,_=fixture()
    assert resolve_manifest(digest(child),lambda _:child)["index_digest"] is None
