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
from sentence_transformers import SentenceTransformer, util
import torch

def top_10_semantic_matches(string_list, query_string):
    model = SentenceTransformer('./all-mpnet-base-v2') 
    
    all_texts = [query_string] + string_list
    embeddings = model.encode(all_texts, convert_to_tensor=True)
    
    query_embedding = embeddings[0]
    string_embeddings = embeddings[1:]
    
    cos_scores = util.cos_sim(query_embedding, string_embeddings)[0]
    
    top_k = min(10, len(string_list))
    top_indices = torch.topk(cos_scores, k=top_k).indices
    
    return [string_list[i] for i in top_indices]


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

def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)

#Please convert the triples from chains of thought into the second paragraph.
def llm_gen(q,qe,graph):
    qe=','.join(qe)
    graph=','.join(graph)
    prompt='''The question is '''+ q+"The entities in question are"+qe+'''The knowledge graph triples are '''+ graph+\
    '''
    Please gradually derive the answer starting with the entities in the question based on the given knowledge graph triples.  
    Each reasoning step must be strictly based on the triple relation, and the path must be continuous and verifiable. 
    Here is an example of the format for reasoning chains: 
    Step 1: (entity in question, relation X, entity A)  
    Step 2: (entity A, relation Y, entity B)  
    ...  
    Step N: (entity Z, relation K, answer)  
    Only return the reasoning chains.'''
    model="deepseek"
    ans=query(prompt, model)
    return ans

def llm_gen_t(q,qe,ae,graph):
    qe=','.join(qe)
    graph=','.join(graph)
    ae=','.join(ae)
    prompt='''The question is '''+ q+"The entities in question are"+qe+"The entities in answer are"+ae+'''The knowledge graph triples are '''+ graph+\
    '''
    Please generate reasoning chains from the entities in the question to the entities in the answer based on the given knowledge graph triples. 
    Each reasoning step must be strictly based on the triple relation, and the path must be continuous and verifiable. 
    Here is an example of the format for reasoning chains: 
    Step 1: (entity in question, relation X, entity A)  
    Step 2: (entity A, relation Y, entity B)  
    ...  
    Step N: (entity Z, relation K, entity in answer)  
    Only return the reasoning chains.'''
    
    model="deepseek"
    ans=query(prompt, model)
    return ans

def llm_gen_f(q,qe,graph):
    qe=','.join(qe)
    graph=','.join(graph)
    prompt='''The question is '''+ q+"The entities in question are"+qe+'''The knowledge graph triples are '''+ graph+\
    '''
    Please gradually derive the answer starting with the entities in the question based on the given knowledge graph triples. 
    Each reasoning step must be strictly based on the triple relation, and the path must be continuous and verifiable. 
    Then please replace some entities or relationships in the reasoning chains with similar erroneous content or replace some steps with different ones.
    Here is an example of the format for reasoning chains: 
    Step 1: (entity in question, relation X, entity A)  
    Step 2: (entity A, relation Y, entity B)  
    ...  
    Step N: (entity Z, relation K, answer)  
    '''
    model="deepseek"
    ans=query(prompt, model)
    return ans


def judge(ans,a):
    #ansr=ans.split('Step')  #split by steps
    #ss=ansr[len(ansr)-1]
    acc = eval_acc(ans, a)
    if acc>0.9: return True
    else: return False

def gen_eva(args):
    input_dir1 = os.path.join('dataset', args.d)
    dataset1 = load_dataset('parquet', data_dir=input_dir1, split=args.split)
    output_dir = os.path.join('dataset/datakg')
    dataset = dataset1.to_pandas()
    df = pd.DataFrame()
    question=[]
    answer=[]
    typee=[]
    kgs=[]
    correctness=[]
    steps=[]  

    pbar = tqdm(total=len(dataset),desc='generate')
    for i in range(len(dataset)):
        q=dataset.loc[i,'question']
        question.append(q)
        a=dataset.loc[i,'answer']
        answer.append(a)
        typee.append('kg')

        qe=dataset.loc[i,'q_entity']
        ae=dataset.loc[i,'a_entity']
        ind=[]
        for tri in dataset.loc[i,'graph']:
            ans=','.join(tri)
            ind.append(ans)
        graph=top_10_semantic_matches(ind, q)
        #print(graph)

        kg=[]
        kgrr=[]
        step=[]
        numt=0
        numf=0
        for i in range(8):
            aaaa=0
            ans=''
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen(q,qe,graph)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=judge(ans,ae)
            if ff==True: numt=numt+1
            else: numf=numf+1
            kg.append(ans)
            kgrr.append(ff)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)

        if numt==0: 
            ans=''
            aaaa=0
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen_t(q,qe,ae,graph)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=True
            kg.append(ans)
            kgrr.append(ff)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)
        
        if numf==0: 
            aaaa=0
            ans=''
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen_f(q,qe,graph)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=False
            kg.append(ans)
            kgrr.append(ff)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)
        

        kgs.append(kg)
        correctness.append(kgrr)
        steps.append(step)
        pbar.update(1)
    pbar.close()

    df['prompt']=question
    df['reference']=answer
    df['dataset']=typee
    df['completions']=kgs
    df['correctness']=correctness
    df['steps']=steps
    #df.to_parquet('data.parquet')
    df.to_parquet(output_dir+'2.parquet')

if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--d', '-d', type=str, default='rog-webqsp')
    argparser.add_argument('--split', type=str, default='train')
    argparser.add_argument('--output_path', type=str, default='dataset/select')

    args = argparser.parse_args()

    gen_eva(args)
