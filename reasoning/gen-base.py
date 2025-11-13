import os
import argparse
from datasets import load_dataset, Dataset
from multiprocessing import Pool
from pandas import DataFrame
from llm import query
from tqdm import tqdm
import pandas as pd
import re
import traceback
import string
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import SentenceTransformer, util
import torch

#device = "cuda" if torch.cuda.is_available() else "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] ='3'
# load model
model_path = "base model road"  
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).cuda()

def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s

def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1

def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    else:
        return 2 * precision * recall / (precision + recall), precision, recall


def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0

def score_qa_pair(question, answer):

    text = f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{answer}<|eot_id|>"
    

    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        max_length=8192 
        truncation=True
    ).to(model.device)
    
  
    with torch.no_grad():
        outputs = model(**inputs)
    

    score = outputs.logits[0].item()
    return score

def llm_gen(q):

    prompt='''The question is '''+ q+'''The related graph is'''+\
    '''
    . Please think step by step and generate the chains of thought based on the question.
    Only return the chains of thought and the answer. 
    If there are more than one possible chains of thought, please return them all.
    '''
    model="llama3.1-8b"
    ans=query(prompt, model)
    return ans

def gen_eva(args):
    input_dir1 = os.path.join('dataset', args.d)
    dataset1 = load_dataset('parquet', data_dir=input_dir1, split=args.split)
    #output_dir = os.path.join('dataset/cotkg')
    dataset = dataset1.to_pandas()
    
    true=[]
    k=dataset['answer']
    #print(len(k))
    true=list(k.astype(str))

    pred=[]
    #pbar = tqdm(total=1000,desc='generate')
    pbar = tqdm(total=len(dataset),desc='generate')
    for i in range(len(dataset)):
        q=dataset.loc[i,'question']
    
        steps=[]
        for j in range(8):
            while(1):
                try: ss=llm_gen(q)
                except Exception as e:
                    traceback.print_exc()
                if len(ss)!=0: 
                    steps.append(ss)
                    break
        mstep=''
        mreward=-100
        for step in steps:
            step_reward = score_qa_pair(q,step) 
            if step_reward>mreward:
                mstep=step
                mreward=step_reward
        pred.append(mstep)
        pbar.update(1)
    pbar.close()

    acc_list = []
    hit_list = []
    f1_list = []
    precission_list = []
    recall_list = []
    pbar = tqdm(total=len(pred),desc='evaluate')
    for prediction, answer in zip(pred,true):
        prediction = prediction.replace("|", "\n")
        answer = answer.split(" ")
        prediction = prediction.split("\n")

        f1_score, precision_score, recall_score = eval_f1(prediction, answer)
        f1_list.append(f1_score)
        precission_list.append(precision_score)
        recall_list.append(recall_score)
        prediction_str = " ".join(prediction)
        acc = eval_acc(prediction_str, answer)
        hit = eval_hit(prediction_str, answer)
        acc_list.append(acc)
        hit_list.append(hit)
        pbar.update(1)
    pbar.close()

    acc = sum(acc_list) * 100 / len(acc_list)
    hit = sum(hit_list) * 100 / len(hit_list)
    f1 = sum(f1_list) * 100 / len(f1_list)
    pre = sum(precission_list) * 100 / len(precission_list)
    recall = sum(recall_list) * 100 / len(recall_list)
    

    print(f"Accuracy: {acc:.4f}")
    print(f"Hit: {hit:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    #argparser.add_argument('--data_path', type=str, default='dataset/cot_index')
    argparser.add_argument('--d', '-d', type=str, default='rog-cwq')
    argparser.add_argument('--split', type=str, default='test')
    argparser.add_argument('--output_path', type=str, default='dataset/select')
   # argparser.add_argument('--undirected', action='store_true', help='whether the graph is undirected')
    
    args = argparser.parse_args()

    gen_eva(args)
