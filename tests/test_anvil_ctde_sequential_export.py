"""Offline transfer and object-export helper tests; no cloud writes."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import pytest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from anvil_ctde_sequential_export import copy_verified,hash_file,safe_relative,verify_export
from hephaestus.schemas.anvil_ctde import canonical,digest

def test_verified_export_member_no_overwrite(tmp_path):
    a=tmp_path/"a";a.write_bytes(b"checkpoint")
    b=tmp_path/"export"/"b"
    item=hash_file(a)
    copy_verified(a,b,item)
    assert hash_file(b)==item
    with pytest.raises(FileExistsError):copy_verified(a,b,item)
    with pytest.raises(PermissionError):safe_relative("../escape")
    with pytest.raises(ValueError):copy_verified(a,tmp_path/"bad",dict(item,sha256="0"*64))

def test_export_commitment_detects_corruption(tmp_path):
    a=tmp_path/"state";a.write_bytes(b"state")
    doc={"schema":"anvil.ctde-population-export.v1","files":{"state":hash_file(a)},"total_bytes":5}
    (tmp_path/"population.json").write_bytes(canonical(doc))
    assert verify_export(tmp_path,digest(doc))==doc
    a.write_bytes(b"wrong")
    with pytest.raises(ValueError):verify_export(tmp_path,digest(doc))
