"""Direct neural generation diagnostics; no retrieval or external model."""
import argparse
import json
from pathlib import Path
import torch
from .model import AncestorModel, ModelConfig
from .tokenizer import ByteBPE
from .governance import Constitution
from .checkpoints import _hash

QUESTIONS = (
    ("conversation", "Hello. How are you today?", None),
    ("conversation", "What can you help me with?", None),
    ("vocabulary", "Define the word hierarchy.", None),
    ("reading", "A farmer sells wheat and buys tools. What did the farmer purchase?", "tools"),
    ("metaphysics", "Explain what it means for identity to be relational.", None),
    ("theology", "What is the difference between the Creator and a creature?", None),
    ("economics", "Why does specialization increase dependence on other producers?", None),
    ("mathematics", "Give only the number: 7 plus 5 equals", "12"),
    ("changed_premise", "Give only the number: 7 plus 6 equals", "13"),
    ("axioms", "State the three governing imperatives.", None),
)

def examine(path, tokenizer, constitution):
    path=Path(path)
    meta=json.loads(path.with_suffix(".json").read_text())
    if _hash(path)!=meta["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["tokenizer_hash"]!=tokenizer.digest() or state["constitution_hash"]!=constitution.digest():
        raise ValueError("Checkpoint input identity mismatch")
    model=AncestorModel(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model_state"],strict=True)
    model.eval()
    rows=[]
    with torch.no_grad():
        for category,prompt,expected in QUESTIONS:
            ids=tokenizer.encode_structured([("<|AXIOM|>",constitution.axiom_prefix()),("<|CONTEXT|>",""),("<|DERIVE|>",prompt+"\n")])
            generated=[]
            for _ in range(min(160,model.cfg.context_length-len(ids))):
                scores=model(torch.tensor([ids+generated]))[0,-1].clone()
                end_score=scores[tokenizer.special_id("<|END|>")].clone()
                scores[tokenizer.base_vocab_size:]=-torch.inf
                end=tokenizer.special_id("<|END|>")
                scores[end]=end_score
                token=int(scores.argmax())
                if token==end:
                    break
                generated.append(token)
            answer=""
            try:
                answer=tokenizer.decode(generated)
            except UnicodeDecodeError:
                answer=tokenizer.decode(generated[:-1]) if generated else ""
            rows.append({"category":category,"prompt":prompt,"answer":answer,"expected":expected,
                         "exact_pass":None if expected is None else answer.strip().casefold()==expected.casefold()})
    return {"checkpoint_updates":state["completed_updates"],"weight_updates":state.get("weight_updates",state["completed_updates"]),"context":model.cfg.context_length,"rows":rows}

def main():
    p=argparse.ArgumentParser()
    for arg in ("checkpoint","tokenizer","governance","output"):
        p.add_argument("--"+arg,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    result=examine(a.checkpoint,ByteBPE.load(a.tokenizer),Constitution.load(a.governance))
    Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
