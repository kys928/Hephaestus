"""Real two-rank FSDP2 masked Transformer optimization, checkpoint/resume.
CPU fixture uses random tiny GPT2 weights, not the original specialists.
"""
import argparse,json,os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import torch
import torch.distributed as dist
from hephaestus.training.anvil_distributed import (init_group,shard_model,choose_token,consensus,
    optimize_sharded,save_sharded,restore_sharded,gathered_stats)
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.training.anvil_ctde import Transition

def fixture(device,mesh,likelihood_execution="full_sequence"):
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    from transformers import PreTrainedTokenizerFast,GPT2LMHeadModel,GPT2Config
    tok=Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(["Return exactly one JSON object. Evidence and reasoning.",
        '{"option":"pass","rationale":"test","evidence_refs":[],"prediction":"inconclusive"}'],
        trainers.BpeTrainer(vocab_size=300,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["[UNK]","[PAD]","[BOS]","[EOS]"]))
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token="[UNK]",pad_token="[PAD]",
        bos_token="[BOS]",eos_token="[EOS]",chat_template="{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}{% endfor %}")
    torch.manual_seed(7)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer),n_embd=32,n_layer=2,n_head=2,
        n_positions=1024,bos_token_id=tokenizer.bos_token_id,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id))
    teacher=deepcopy(model).requires_grad_(False)
    model=shard_model(model,mesh,mixed=device.type=="cuda")
    actor=HFCooperativeActor(model,tokenizer,PolicyIdentity("planner","sha256:"+"c"*64),
        reference=teacher,execution_device=device,reference_device="cpu",token_selector=choose_token,likelihood_execution=likelihood_execution)
    return actor,[{"input_ids":[tokenizer.bos_token_id,10,11,tokenizer.eos_token_id],"assistant_start":2}]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--cpu-fixture",action="store_true")
    parser.add_argument("--likelihood-execution",choices=("full_sequence","matched_cached"),default="full_sequence")
    args=parser.parse_args()
    torch.set_num_threads(1)
    device,mesh=init_group(cpu_fixture=args.cpu_fixture)
    try:
        actor,replay=fixture(device,mesh,args.likelihood_execution)
        optimizer=torch.optim.AdamW(actor.model.parameters(),lr=1e-4,foreach=False)
        obs={"role":"planner","allowed_options":["pass","propose:align_tokenizer"],"visible_evidence":{}}
        sample=actor.sample(obs,17,max_tokens=48)
        consensus(digest({"prompt":sample.prompt_ids,"generation":sample.generated_ids,"action":sample.action}))
        lp=actor.logprob(obs,sample)
        if abs(float(lp.detach())-sample.old_logprob)>max(.1,.002*sample.tokens):
            raise ValueError("masked likelihood differs")
        t=Transition({},obs,"planner",sample,[0.])
        # Synthetic advantage is deliberately labelled runtime fixture, not
        # counterfactual scientific evidence.
        receipt=optimize_sharded(actor,optimizer,[(t,.5)],replay,replay_admission=lambda x:x==replay)
        ident=asdict(actor.identity)
        ref=save_sharded(args.root,actor.model,optimizer,identity=ident,receipt=receipt)
        before=gathered_stats(actor.model)
        # Compare the resumed next update against uninterrupted optimizer/RNG.
        actor.dirty=False
        step_sample=actor.sample(obs,37,max_tokens=48)
        next_t=Transition({},obs,"planner",step_sample,[0.])
        optimize_sharded(actor,optimizer,[(next_t,-.3)],replay,replay_admission=lambda x:x==replay)
        uninterrupted=gathered_stats(actor.model)
        restored,_=fixture(device,mesh,args.likelihood_execution)
        restored_opt=torch.optim.AdamW(restored.model.parameters(),lr=1e-4,foreach=False)
        restore_sharded(args.root,restored.model,restored_opt,expected_ref=ref,identity=ident)
        if gathered_stats(restored.model)!=before:raise ValueError("cold checkpoint state differs")
        same=restored.sample(obs,37,max_tokens=48)
        if same.generated_ids!=step_sample.generated_ids:raise ValueError("resume sampling differs")
        t2=Transition({},obs,"planner",same,[0.])
        optimize_sharded(restored,restored_opt,[(t2,-.3)],replay,replay_admission=lambda x:x==replay)
        if gathered_stats(restored.model)!=uninterrupted:raise ValueError("resumed optimizer update differs")
        if dist.get_rank()==0:print("CTDE_DISTRIBUTED_QUALIFICATION="+json.dumps({
            "backend":dist.get_backend(),"world_size":dist.get_world_size(),"torch":torch.__version__,"likelihood_execution":args.likelihood_execution,
            "checkpoint_ref":ref,"shards":before,"masked_likelihood_replayed":True,
            "optimizer_resume_exact":True,"actual_transformer_optimizer_updates":3,
            "original_specialist_weights_loaded":False,"scientific_collective_learning":False},sort_keys=True),flush=True)
    finally:dist.destroy_process_group()

if __name__=="__main__":main()
