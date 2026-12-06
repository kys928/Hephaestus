"""Verify the allocation body and readback use one exact mount contract."""
import ast
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import anvil_parallel_stage_control as c
class StageMountTest(unittest.TestCase):
    def test_request_and_guard_share_mounts(self):
        tree=ast.parse(Path(c.__file__).read_text())
        bodies=[n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="body" for t in n.targets)]
        self.assertEqual(len(bodies),1)
        value=next(v for k,v in zip(bodies[0].keys,bodies[0].values) if isinstance(k,ast.Constant) and k.value=="mounts")
        self.assertIsInstance(value,ast.Name)
        self.assertEqual(value.id,"MOUNTS")
        self.assertEqual(c.MOUNTS,{"global":[{"volumeId":c.GLOBAL,"path":"/workspace-global"}]})
        selected={"sku":"cpu3c","vcpus":16,"region":"EU-CZ-1","rate":"0.50"}
        pod={"cloud":"SECURE","cpu":{"id":"cpu3c","vcpuCount":16},"dataCenterId":"EU-CZ-1","disk":80,"mounts":copy.deepcopy(c.MOUNTS),"cost":0.48}
        identity=Mock()
        self.assertIs(c.check(identity,pod,selected),pod)
        for key,bad in (("cloud","COMMUNITY"),("mounts",{"global":[]}),("disk",79),("dataCenterId","EU-NL-1"),("cost",0.51)):
            altered=copy.deepcopy(pod);altered[key]=bad
            with self.assertRaises(PermissionError):c.check(identity,altered,selected)
if __name__=="__main__":unittest.main()
