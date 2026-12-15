import argparse

import pandas as pd
import torch
from datasets import load_dataset
from sacrebleu import sentence_bleu
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    SynthIDTextWatermarkingConfig,
    WatermarkingConfig,
    set_seed,
)

parser= argparse.ArgumentParser()
parser.add_argument("-number", help="Set how many question the model will elaborate", type=int, default=10)#passing how many question we want to elaborate through the command line
parser.add_argument("-model", help="Set the model", type=str,default="Qwen/Qwen2.5-1.5B-Instruct")#passing the model we want to use through the command line
parser.add_argument("-seed", help="Set the seed ", type=int,default=42)#passing the seed we want to use through the command line
args=parser.parse_args()


def hamming_padded(a_ids, b_ids, pad=-1): #hamming distance but padded in order to not make errors based on string lenght
    n = max(len(a_ids), len(b_ids))
    a = list(a_ids) + [pad] * (n - len(a_ids))
    b = list(b_ids) + [pad] * (n - len(b_ids))
    return sum(x != y for x, y in zip(a, b)) / n if n else 0.0

def jaccard_distance(a, b):
    x, y = set(a.lower().split()), set(b.lower().split())
    return 1 - len(x & y) / len(x | y) if x | y else 0.0


def bleu_score(reference, candidate):
    return sentence_bleu(candidate, [reference]).score

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = args.model#selecting model

dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")#Loading Dataset

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",
                                             dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)

model_sentence = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


wm_synthid = SynthIDTextWatermarkingConfig(
    keys=[654, 400, 836, 123, 340, 443, 597, 160, 57],
    ngram_len=5,
) #setting up synthid watermark
wm_kirkenbau=WatermarkingConfig(bias=2.5, seeding_scheme="selfhash") #setting up kirkenbau

index=[]

testi = {"base": [], "controllo": [], "synthid": [], "kirkenbauer": []}


n = min(args.number, len(dataset))


for i,element in enumerate(dataset.select(range(n))): # go through the dataset based on the parameter in the command line
    
    messages = [
    {"role": "user", "content": element["question"]},
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    
    n_prompt = inputs["input_ids"].shape[-1]
    
    set_seed(args.seed+i)
    outputs_base = model.generate(**inputs, max_new_tokens=256,do_sample=True) #generating answer without watermark
    set_seed(args.seed+i)
    outputs_controllo = model.generate(**inputs, max_new_tokens=256,do_sample=True) #generating answer without watermark
    set_seed(args.seed+i)
    outputs_synthid = model.generate(**inputs, max_new_tokens=256,watermarking_config=wm_synthid,do_sample=True)#generating answer with watermark
    set_seed(args.seed+i)
    outpust_kirkenbau=model.generate(**inputs, max_new_tokens=256,watermarking_config=wm_kirkenbau,do_sample=True)
    
    ids_base=outputs_base[0][n_prompt:].tolist() #Removing prompt
    ids_controllo=outputs_controllo[0][n_prompt:].tolist() #Removing prompt
    ids_synthid=outputs_synthid[0][n_prompt:].tolist()
    ids_kirkenbauer=outpust_kirkenbau[0][n_prompt:].tolist()
    
    text_base=tokenizer.decode(ids_base,skip_special_tokens=True)
    text_controllo=tokenizer.decode(ids_controllo,skip_special_tokens=True)
    text_synthid=tokenizer.decode(ids_synthid,skip_special_tokens=True)
    text_kirkenbauer=tokenizer.decode(ids_kirkenbauer,skip_special_tokens=True)
    
    testi["base"].append(text_base)
    testi["controllo"].append(text_controllo)
    testi["synthid"].append(text_synthid)
    testi["kirkenbauer"].append(text_kirkenbauer)
    
    index.append({
        "question": element["question"],
        "risposta_base": text_base,
        
        "risposta_controllo": text_controllo,
        "hamming_controllo": hamming_padded(ids_base, ids_controllo),
        "jaccard_controllo": jaccard_distance(text_base, text_controllo),
        "bleu_controllo": bleu_score(text_base, text_controllo),

        "risposta_synthid": text_synthid,
        "hamming_synthid": hamming_padded(ids_base, ids_synthid),
        "jaccard_synthid": jaccard_distance(text_base, text_synthid),
        "bleu_synthid": bleu_score(text_base, text_synthid),

        "risposta_kirkenbauer": text_kirkenbauer,
        "hamming_kirkenbauer": hamming_padded(ids_base, ids_kirkenbauer),
        "jaccard_kirkenbauer": jaccard_distance(text_base, text_kirkenbauer),
        "bleu_kirkenbauer": bleu_score(text_base, text_kirkenbauer),
    })
    
        

emb = {nome: model_sentence.encode(lista, batch_size=64)
       for nome, lista in testi.items()}


index.append({
    "similarity_controllo": model.similarity(emb["base"], emb["controllo"]),#cosine similarity controllo
    "similarity_synthid": model.similarity(emb["base"], emb["synthid"]),#cosine similarity synthid
    "similarity_kirkenbauer": model.similarity(emb["base"], emb["kirkenbauer"]),#cosine similarity kirkenbauer
})  


df = pd.DataFrame(index)

df.to_csv("results.csv", index=False)


