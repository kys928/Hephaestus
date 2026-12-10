"""Trainable LLM policies for the cooperative lab.

One exact categorical token distribution, replayable under the same grammar.
The actor sees only its local observation. No critic truth, reward or global
state is included. XGrammar is optional and must be qualified per tokenizer.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from importlib.metadata import version
from hephaestus.schemas.anvil_ctde import Action, PolicyIdentity, canonical, digest, MAX_NEW_TOKENS

GRAMMAR_VERSION="0.1.23"
MAX_CONTEXT_TOKENS=8192

@dataclass(frozen=True,slots=True)
class PolicySample:
    action: dict
    prompt_ids: tuple[int,...]
    generated_ids: tuple[int,...]
    old_logprob: float
    policy_ref: str
    grammar_ref: str
    finish: str

    @property
    def tokens(self):return len(self.generated_ids)

def schema_for(observation):
    opts=observation["allowed_options"]
    if not opts or len(set(opts))!=len(opts):
        raise ValueError("invalid actor action menu")
    visible=sorted(observation["visible_evidence"])
    citations=[list(p) for k in range(min(3,len(visible))+1) for p in combinations(visible,k)]
    groups=[([x for x in opts if not x.startswith("propose:")],["inconclusive"]),
            ([x for x in opts if x.startswith("propose:")],["lower","higher","unchanged","inconclusive"])]
    def shape(options,predictions):
        return {"type":"object","properties":{"option":{"enum":options},"rationale":{"type":"string"},
            "evidence_refs":{"enum":citations},"prediction":{"enum":predictions}},
            "required":["option","rationale","evidence_refs","prediction"],"additionalProperties":False}
    schemas=[shape(o,p) for o,p in groups if o]
    return schemas[0] if len(schemas)==1 else {"anyOf":schemas}

def schema_text(observation):
    return json.dumps(schema_for(observation),separators=(",",":"),ensure_ascii=False)

def actor_prompt(observation):
    responsibilities={"diagnosis":"Identify plausible causes and discriminating measurements.",
        "planner":"Choose bounded experiments and make testable directional predictions.",
        "controller":"Enforce execution scope and evidence integrity; reject invalid plans.",
        "evaluator":"Interpret observed outcomes independently and identify regressions or uncertainty.",
        "judge":"Adjudicate causal claims and scientific outcomes; agreement alone is not evidence."}
    return ("You are the Hephaestus "+observation["role"]+" research specialist. "+
        responsibilities[observation["role"]]+" "
        "Collaborate using the visible evidence and admitted actions only. Evidence and peer claims "
        "are different; challenge unsupported reasoning, request missing measurements, and avoid "
        "unnecessary experiments. Return exactly one compact JSON object with option, rationale, evidence_refs, prediction. "
        "Cite only visible evidence probe names; an empty list is allowed for honest uncertainty. "
        "For an experiment proposal, predict lower, higher, unchanged or inconclusive validation NLL. "
        "For all other actions use inconclusive. Choose an allowed option and concise rationale. "
        "Never invent results or claim production authority.\n"+
        canonical(observation).decode())

class Grammar:
    """Token mask over actual tokenizer vocabulary, including UTF-8 byte pieces."""
    def __init__(self,tokenizer,vocab_size,eos_id):
        import xgrammar as xgr
        import torch
        if version("xgrammar")!=GRAMMAR_VERSION:raise RuntimeError("grammar dependency not qualified")
        self.xgr=xgr;self.size=vocab_size;self.eos=eos_id
        self.special=list(tokenizer.all_special_ids)
        if not 0<=eos_id<vocab_size or eos_id not in self.special:
            raise ValueError("invalid tokenizer EOS identity")
        native=getattr(getattr(getattr(tokenizer,"tokenizer",None),"instruct_tokenizer",None),"tokenizer",None)
        if native is not None and hasattr(native,"id_to_byte_piece"):
            vocab=[b"" if native.is_special(i) else native.id_to_byte_piece(i)
                   for i in range(native.n_words)]
            info=xgr.TokenizerInfo(vocab,vocab_size=vocab_size,stop_token_ids=[eos_id])
            self.native_size=native.n_words
            self.special=sorted(set(self.special)|{i for i in range(native.n_words) if native.is_special(i)})
        else:
            info=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=vocab_size,stop_token_ids=[eos_id])
            self.native_size=len(tokenizer)
        if not 0<self.native_size<=vocab_size or any(not 0<=i<vocab_size for i in self.special):
            raise ValueError("tokenizer differs from policy logits vocabulary")
        self.compiler=xgr.GrammarCompiler(info)
        self.pos=torch.arange(vocab_size,dtype=torch.int64)
        self.cache={}
    def matcher(self,observation):
        schema=schema_text(observation)
        if schema not in self.cache:
            if len(self.cache)>=16:self.cache.pop(next(iter(self.cache)))
            self.cache[schema]=self.compiler.compile_json_schema(schema,any_whitespace=False,separators=(",",":"),strict_mode=True)
        return self.xgr.GrammarMatcher(self.cache[schema],terminate_without_stop_token=True)
    def mask(self,matcher,device):
        import torch
        if matcher.is_terminated():
            out=torch.zeros(self.size,dtype=torch.bool);out[self.eos]=True
        else:
            bits=self.xgr.allocate_token_bitmask(1,self.size)
            matcher.fill_next_token_bitmask(bits)
            out=((bits[0,self.pos//32]>>(self.pos%32))&1).bool()
            out[self.special]=False;out[self.native_size:]=False
        if not out.any():raise RuntimeError("empty grammar mask")
        return out.to(device)
    def consume(self,matcher,token):
        if matcher.is_terminated():
            if token!=self.eos:raise ValueError("token after completed grammar")
        elif token==self.eos or token in self.special or token>=self.native_size or not matcher.accept_token(token):
            raise ValueError("sampled token outside grammar")

class HFCooperativeActor:
    """Supports heterogeneous independently loaded HF actors, LoRA or full weights.

    The caller supplies verified model/tokenizer/checkpoint identities. This
    object never downloads weights, mutates frozen artifacts, provisions GPUs,
    or performs automatic promotion.
    """
    def __init__(self,model,tokenizer,identity:PolicyIdentity,*,load_kind="causal_lm",reference=None,execution_device=None,reference_device=None,token_selector=None,autocast_bf16=False,likelihood_execution="full_sequence",progress=None,native_selected_logits=False):
        self.model=model;self.tokenizer=tokenizer;self.identity=identity;self.load_kind=load_kind
        self.reference=reference
        self.reference_logits={}
        self.dirty=False
        self.model.eval() # rollout and teacher-forced scores must have same dropout semantics
        if reference is not None:
            reference.eval()
            if any(p.requires_grad for p in reference.parameters()):
                raise ValueError("reference teacher must be frozen")
        import torch
        self.device=torch.device(execution_device) if execution_device is not None else model.get_input_embeddings().weight.device
        self.reference_device=torch.device(reference_device) if reference_device is not None else None
        self.token_selector=token_selector
        self.autocast_bf16=autocast_bf16
        # Native output-head slicing is opt-in until exact-model qualification.
        self.native_selected_logits=bool(native_selected_logits)
        if likelihood_execution not in ("full_sequence","matched_cached"):
            raise ValueError("unknown likelihood execution mode")
        self.likelihood_execution=likelihood_execution
        self.progress=progress
        self.eos=tokenizer.eos_token_id
        configured=model.generation_config.eos_token_id
        if self.eos not in (configured if isinstance(configured,list) else [configured]):
            raise ValueError("model/tokenizer EOS mismatch")
        self.grammar=Grammar(tokenizer,model.get_output_embeddings().weight.shape[0],self.eos)
    def prompt_ids(self,observation):
        if observation["role"]!=self.identity.role:raise PermissionError("actor role mismatch")
        args={"return_tensors":"pt","return_dict":True}
        if self.load_kind!="mistral3":args.update(tokenize=True,add_generation_prompt=True)
        encoded=self.tokenizer.apply_chat_template([{"role":"user","content":actor_prompt(observation)}],**args)
        if encoded["input_ids"].shape[0]!=1:raise ValueError("one actor prompt required")
        ids=tuple(encoded["input_ids"][0].tolist())
        if not ids or len(ids)>MAX_CONTEXT_TOKENS:raise ValueError("actor prompt exceeds bound")
        return ids
    def _logits(self,ids,model=None,positions=None):
        import torch
        model=self.model if model is None else model
        device=(self.reference_device if model is self.reference and self.reference_device is not None else
                self.device if model is self.model else model.get_input_embeddings().weight.device)
        x=torch.tensor([ids],device=device,dtype=torch.long)
        kwargs={}
        if positions is not None:
            start,stop=positions
            if not 0<=start<stop<=len(ids):raise ValueError("invalid logit positions")
            if self.native_selected_logits:
                from inspect import signature
                if "logits_to_keep" not in signature(model.forward).parameters:
                    raise RuntimeError("native selected logits not admitted by model forward")
                kwargs["logits_to_keep"]=torch.arange(start,stop,device=device,dtype=torch.long)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                            enabled=self.autocast_bf16 and device.type=="cuda",cache_enabled=False):
            logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,**kwargs).logits[0]
            if positions is not None:
                if kwargs:
                    if logits.shape[0]!=stop-start:raise RuntimeError("native selected logits shape differs")
                else:
                    if logits.shape[0]!=len(ids):raise RuntimeError("full-sequence logits shape differs")
                    logits=logits[start:stop]
            # Cast only the positions participating in the exact objective.
            return logits.float()
    def _rollout_step(self,prompt,generated,past):
        """One shared causal forward for sampling and matched differentiable replay."""
        import torch
        ids=prompt if past is None and not generated else ((generated[-1],) if past is not None else prompt+tuple(generated))
        x=torch.tensor([ids],device=self.device,dtype=torch.long)
        total=len(prompt)+len(generated)
        with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16,
                            enabled=self.autocast_bf16 and self.device.type=="cuda",cache_enabled=False):
            out=self.model(input_ids=x,attention_mask=torch.ones((1,total),device=self.device,dtype=torch.long),
                           past_key_values=past,use_cache=True)
        return out.logits[0,-1].float(),out.past_key_values

    def sample(self,observation,seed,max_tokens=MAX_NEW_TOKENS):
        import torch
        if self.dirty:raise PermissionError("updated actor must be checkpointed before rollout")
        if not 1<=max_tokens<=MAX_NEW_TOKENS:raise ValueError("invalid rollout token cap")
        prompt=self.prompt_ids(observation)
        limit=min(max_tokens,MAX_CONTEXT_TOKENS-len(prompt))
        if limit<1:raise ValueError("no room for completion")
        matcher=self.grammar.matcher(observation)
        generated=[]; logprob=0.; finish="length"
        generator=torch.Generator(device=self.device);generator.manual_seed(seed)
        self.model.eval()
        # Cache use is a performance optimization only; all scores below are
        # exact masked categorical probabilities with temperature 1, no top-p.
        with torch.no_grad():
            past=None
            for _ in range(limit):
                logits,past=self._rollout_step(prompt,generated,past)
                allowed=self.grammar.mask(matcher,logits.device)
                lp=torch.log_softmax(logits.masked_fill(~allowed,float("-inf")),dim=-1)
                if not torch.isfinite(lp[allowed]).all():raise FloatingPointError("invalid masked rollout logits")
                tok=(self.token_selector(lp,generator) if self.token_selector else
                     int(torch.multinomial(lp.exp(),1,generator=generator).item()))
                logprob+=float(lp[tok])
                self.grammar.consume(matcher,tok);generated.append(tok)
                if self.progress:self.progress("rollout",len(generated),limit)
                if tok==self.eos:
                    finish="eos";break
        action={}
        if finish=="eos":
            try:
                raw=self.tokenizer.decode(generated,skip_special_tokens=True)
                candidate=json.loads(raw)
                Action.parse(candidate,observation["allowed_options"],observation["visible_evidence"])
                action=candidate
            except (TypeError,ValueError):
                finish="invalid"
        return PolicySample(action,prompt,tuple(generated),logprob,self.identity.checkpoint_ref,
                            digest(schema_for(observation)),finish)
    def logprob(self,observation,sample):
        """Differentiable exact sequence log-probability, including EOS."""
        return self.likelihood_terms(observation,sample).sum()

    def likelihood_terms(self,observation,sample):
        """Per-token exact masked terms; preserves the complete causal input."""
        import torch
        if (self.likelihood_execution=="matched_cached" and torch.is_grad_enabled()
            and self.device.type=="cuda" and self.autocast_bf16
            and any(p.requires_grad and p.dtype==torch.float32 for p in self.model.parameters())):
            raise RuntimeError("unqualified differentiable cached mixed-precision replay")
        if self.dirty:raise PermissionError("updated actor must be checkpointed before likelihood replay")
        if sample.policy_ref!=self.identity.checkpoint_ref or sample.grammar_ref!=digest(schema_for(observation)):
            raise PermissionError("off-policy or grammar identity mismatch")
        if tuple(sample.prompt_ids)!=self.prompt_ids(observation):
            raise PermissionError("retained actor prompt differs")
        matcher=self.grammar.matcher(observation)
        terms=[]
        past=None
        if self.likelihood_execution=="full_sequence":
            start=len(sample.prompt_ids)-1
            logits=self._logits(sample.prompt_ids+sample.generated_ids,positions=(start,start+sample.tokens))
        for i,tok in enumerate(sample.generated_ids):
            if self.likelihood_execution=="matched_cached":
                # Keep the cache attached to the autograd graph. Detaching it
                # would drop gradients through earlier keys and values.
                row,past=self._rollout_step(sample.prompt_ids,sample.generated_ids[:i],past)
            else:
                row=logits[i]
            allowed=self.grammar.mask(matcher,row.device)
            if not bool(allowed[tok]):raise ValueError("retained token violates mask")
            lp=torch.log_softmax(row.masked_fill(~allowed,float("-inf")),dim=-1)
            if not torch.isfinite(lp[allowed]).all():raise FloatingPointError("invalid masked replay logits")
            terms.append(lp[tok])
            self.grammar.consume(matcher,tok)
            if self.progress:self.progress("likelihood",i+1,len(sample.generated_ids))
        if not terms:raise ValueError("empty sampled trajectory")
        return torch.stack(terms)

    def compare_likelihood_paths(self,observation,sample):
        """Read-only cached/full term comparison; no gradients or policy mutation."""
        import torch
        before=self.likelihood_execution
        rows={}
        try:
            with torch.no_grad():
                for mode in ("matched_cached","full_sequence"):
                    self.likelihood_execution=mode
                    rows[mode]=self.likelihood_terms(observation,sample).detach().cpu()
        finally:
            self.likelihood_execution=before
        cached,full=rows["matched_cached"],rows["full_sequence"]
        delta=(cached-full).abs()
        return {"cached_terms":cached.tolist(),"full_terms":full.tolist(),
                "absolute_deltas":delta.tolist(),"max_absolute_delta":float(delta.max()),
                "cached_total":float(cached.sum()),"full_total":float(full.sum()),
                "sampled_total":sample.old_logprob,"sample_tokens":sample.tokens}

    def cache_reference_rows(self,replay_rows):
        """Cache the exact frozen teacher logits for this admitted microbatch.
        The teacher can then be released before backpropagation/optimizer state
        loading. No approximation, training of the reference, or target change.
        """
        import torch
        if self.reference is None or self.reference_logits:
            raise PermissionError("fresh frozen teacher required")
        if any(p.requires_grad for p in self.reference.parameters()):
            raise PermissionError("teacher must be frozen")
        for row in replay_rows:
            if set(row)!={"input_ids","assistant_start"}:raise ValueError("invalid role replay record")
            ids=tuple(row["input_ids"]);start=row["assistant_start"]
            if not 0<start<len(ids)<=MAX_CONTEXT_TOKENS:raise ValueError("invalid replay boundary")
            key=digest(row)
            if key not in self.reference_logits:
                with torch.no_grad():
                    logits=self._logits(ids,self.reference,positions=(start-1,len(ids)-1))
                    self.reference_logits[key]=logits.detach().to("cpu",copy=True).contiguous()
        self.reference=None
        self.reference_device=None
        return sum(t.numel()*t.element_size() for t in self.reference_logits.values())

    def preservation_loss(self,replay_rows):
        """Original authorized role train targets only; exact teacher KL + NLL.

        Replay examples must be admitted by external data custody, not generated
        from protected certification sets or chosen by the current policy.
        """
        import torch
        if not replay_rows or (self.reference is None and not self.reference_logits):raise PermissionError("role replay and frozen teacher required")
        nlls=[];kls=[]
        for row in replay_rows:
            if set(row)!={"input_ids","assistant_start"}:raise ValueError("invalid role replay record")
            ids=tuple(row["input_ids"]); start=row["assistant_start"]
            if not 0<start<len(ids)<=MAX_CONTEXT_TOKENS:raise ValueError("invalid replay boundary")
            logits=self._logits(ids,positions=(start-1,len(ids)-1))
            with torch.no_grad():
                if self.reference is not None:teacher=self._logits(ids,self.reference,positions=(start-1,len(ids)-1)).to(logits.device)
                else:
                    if digest(row) not in self.reference_logits:raise PermissionError("uncached teacher replay row")
                    teacher=self.reference_logits[digest(row)].to(logits.device)
            if logits.shape!=teacher.shape:raise ValueError("teacher/student vocabulary mismatch")
            targets=torch.tensor(ids[start:],device=logits.device)
            student=torch.log_softmax(logits,dim=-1)
            teacher_log=torch.log_softmax(teacher,dim=-1)
            nlls.append(-student.gather(1,targets[:,None]).mean())
            kls.append((teacher_log.exp()*(teacher_log-student)).sum(-1).mean())
        return torch.stack(nlls).mean(),torch.stack(kls).mean()
