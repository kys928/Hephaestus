"""Read-only inventory of existing paid regional storage; no file mutations."""
import os,json
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.anvil_live_lease import REGIONAL
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing
def main():
    q=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    v=q._request("https://api.runpod.io/v2/network-volumes/"+REGIONAL,"GET",None)
    if v.get("id")!=REGIONAL or type(v.get("size")) is not int:
        raise PermissionError("exact volume and capacity unavailable")
    config=RunPodConfig("EU-CZ-1",REGIONAL,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")
    storage=RunPodNetworkVolumeStorage.from_boto3(config,EnvironmentSecretsProvider())
    storage.head_volume()
    count=total=0
    cursor=None;seen=set()
    for _ in range(250):
        args={"Bucket":REGIONAL,"MaxKeys":1000}
        if cursor:args["ContinuationToken"]=cursor
        r=storage.client.list_objects_v2(**args)
        for obj in r.get("Contents",[]):
            size=obj["Size"]
            if type(size) is not int or size<0:raise ValueError("invalid size")
            total+=size;count+=1
        if not r.get("IsTruncated",False):break
        cursor=r.get("NextContinuationToken")
        if not cursor or cursor in seen:raise ValueError("inventory pagination incomplete")
        seen.add(cursor)
    else:raise ValueError("inventory exceeds bound")
    print("CTDE_REGIONAL_CAPACITY="+json.dumps({"volume_capacity_gb":v["size"],"listed_bytes":total,
        "objects":count,"inventory_complete":True,"approximate_unlisted_capacity_bytes":max(0,v["size"]*10**9-total),
        "staging_three_base_models_bytes":32101346632,"no_writes":True},sort_keys=True),flush=True)
if __name__=="__main__":main()
