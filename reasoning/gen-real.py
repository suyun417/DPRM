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
import json
from sentence_transformers import SentenceTransformer, util
import torch

os.environ["CUDA_VISIBLE_DEVICES"] ='1,2,3,4,5'
#device = "cuda" if torch.cuda.is_available() else "cpu"
device1 = torch.device(f"cuda:{2}")
# load model
policy_model1 = AutoModelForCausalLM.from_pretrained("cot-prm road").to(device1)  #cot
policy_model2 = AutoModelForCausalLM.from_pretrained("kg-prm road").to(device1)  #kg
device2 = torch.device(f"cuda:{3}")
ref_model = AutoModelForCausalLM.from_pretrained("ref model road").to(device)
tokenizer = AutoTokenizer.from_pretrained("corresponding road")  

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

def compute_step_reward(policy_model, ref_model, step_text, prev_steps=""):
    
    full_context = prev_steps + step_text if prev_steps else step_text
    inputs1 = tokenizer(full_context, return_tensors="pt").to(device1)
    inputs11= tokenizer(prev_steps, return_tensors="pt").to(device1)
    inputs2 = tokenizer(full_context, return_tensors="pt").to(device2)
    inputs22 = tokenizer(prev_steps, return_tensors="pt").to(device2)

    with torch.no_grad():
        policy_logits1 = policy_model(**inputs1).logits
        policy_log_probs1 = torch.log_softmax(policy_logits1, dim=-1)
        policy_logits11 = policy_model(**inputs11).logits
        policy_log_probs11 = torch.log_softmax(policy_logits11, dim=-1)
        policy_log_probs1=policy_log_probs1[0, -len(inputs1.input_ids):].mean()
        policy_log_probs11=policy_log_probs11[0, -len(inputs11.input_ids):].mean()
        policy_step_log_prob=policy_log_probs1-policy_log_probs11

    with torch.no_grad():
        ref_logits2 = ref_model(**inputs2).logits
        ref_log_probs2 = torch.log_softmax(ref_logits2, dim=-1)
        ref_logits22 = ref_model(**inputs22).logits
        ref_log_probs22 = torch.log_softmax(ref_logits22, dim=-1)
        ref_log_probs2=ref_log_probs2[0, -len(inputs2.input_ids):].mean()
        ref_log_probs22=ref_log_probs22[0, -len(inputs22.input_ids):].mean()
        ref_step_log_prob = ref_log_probs2-ref_log_probs22

    ref_step_log_prob = ref_step_log_prob.to(device1)
    reward = 0.05 * (policy_step_log_prob - ref_step_log_prob)  # β=0.05
    return reward.item()


#Please convert the triples from chains of thought into the second paragraph.
def llm_genc(q,cot,mkg):
    prompt='''The question is '''+ q+'''. The previous steps of chains of thought are'''+cot+'''. The relevant triple is'''+mkg+\
    '''
    . Please generate the next step of chains of thought based on the question, the previous steps and the relevant triple.
    Only return the next step. If there are more than one possible results, please return them all.
    If the next step is the last one, please give the final answer as well.
    The following are examples for the final answer.
    Answer: xx
    The answer is xx.
    '''
    model="llama3.1-8b"
    ans=query(prompt, model)
    return ans

def llm_genk(q,mstep,graph):
    graph=' '.join(graph)
    prompt='''The question is '''+ q+'''. The step of chain of thought is'''+mstep+'''. The relevant knowledge graph triples are'''+graph+\
    '''
    . Please retrieve and generate triples based on the question and the relevant knowledge graph triples.
    The head entities of the triples are from the step of chains of thought.
    Only return the triples. If there are more than one possible triples, please return them all.
    The following are examples for a triple.
    (entity in chain of thought, relation X, entity A)
    '''
    model="llama3.1-8b"
    ans=query(prompt, model)
    return ans

def llm_gen(q,cot,kg):
    prompt='''The question is '''+ q+'''The chains of thought are '''+ cot+'''. The KG reasoning paths are'''+kg+\
    '''
    Please convert each KG triple into a sentence and connect the sentences into a paragraph.
    Please generate as many answers as possible for the question based on the chains of thought and the generated paragraph.
    Only return the answers. If there are more than one answer, please use \'|\' to split them.
    '''
    model="llama3.1-8b"
    ans=query(prompt, model)
    return ans

def top_25_semantic_matches(string_list, query_string):
    model = SentenceTransformer('./all-mpnet-base-v2') 
    #print(string_list)
    all_texts = [query_string] + string_list
    embeddings = model.encode(all_texts, convert_to_tensor=True)
    
    query_embedding = embeddings[0]
    string_embeddings = embeddings[1:]
    
    cos_scores = util.cos_sim(query_embedding, string_embeddings)[0]
    
    top_k = min(25, len(string_list))
    top_indices = torch.topk(cos_scores, k=top_k).indices
    
    return [string_list[i] for i in top_indices]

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
    pbar = tqdm(total=1000,desc='generate')
    #pbar = tqdm(total=len(dataset),desc='generate')
    for i in range(1000):
        q=dataset.loc[i,'question']
        cot=''
        kgr=''
        mstep=''
        mkg=''
        while(1):
            
            ind=[]
            for tri in dataset.loc[i,'graph']:
                ans=','.join(tri)
                ind.append(ans)
            graph=top_25_semantic_matches(ind, q+mstep)

            kgs=[]
            for j in range(8):
                while(1):
                    try: kk=llm_genk(q,mstep,graph)
                    except Exception as e:
                        traceback.print_exc()
                    if len(kk)!=0:
                        kgs.append(kk)
                        break
            mkg=''
            mreward=-100
            for kg in kgs:
                step_reward = compute_step_reward(policy_model2, ref_model, kg, kgr)
                if step_reward>mreward:
                    mkg=kg
                    mreward=step_reward
            kgr=kgr+mkg


            steps=[]
            for j in range(8):
                while(1):
                    try: ss=llm_genc(q,cot,mkg)
                    except Exception as e:
                        traceback.print_exc()
                    if len(ss)!=0: 
                        steps.append(ss)
                        break
            mstep=''
            mreward=-100
            for step in steps:
                step_reward = compute_step_reward(policy_model1, ref_model, step,cot) 
                if step_reward>mreward:
                    mstep=step
                    mreward=step_reward
            cot=cot+mstep
            
            if 'answer' or 'Answer' in mstep: 
                while(1):
                    try: fans=llm_gen(q,cot,kgr)
                    except Exception as e:
                        traceback.print_exc()
                    if len(fans)!=0: break
                break
            
        pred.append(fans)
        pbar.update(1)
    pbar.close()
    '''with open('fansnew.json','w') as file:
        json.dump(pred,file)'''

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
