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


#Please convert the triples from chains of thought into the second paragraph.
def llm_gen(cot):
    prompt='''The chain of thought is '''+ cot+\
    '''
    Please convert the given chain of thought into KG paths.  
    Each KG path must be strictly based on the triple relation, and the path must be continuous and verifiable. 
    Here is an example of the format for KG paths: 
    Step 1: (entity in question, relation X, entity A)  
    Step 2: (entity A, relation Y, entity B)  
    ...  
    Step N: (entity Z, relation K, answer)  
    Only return the KG paths.'''
    model="deepseek"
    ans=query(prompt, model)
    return ans

def gen_eva(args):
    dataset1 = load_dataset('parquet', data_files='./dataset/datacot2.parquet', split=args.split)
    output_dir = os.path.join('dataset/cot')
    dataset = dataset1.to_pandas()
    df = pd.DataFrame()
    typee=[]
    kgs=[]
    steps=[]  

    pbar = tqdm(len(dataset),desc='generate')
    for i in range(len(dataset)):
        q=dataset.loc[i,'prompt']
        a=dataset.loc[i,'reference']
        typee.append('kg')
        cots=dataset.loc[i,'completions']
        
        for cot in cots:
            kg=[]
            step=[]
            aaaa=0
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen(cot)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            kg.append(ans)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)

        kgs.append(kg)
        steps.append(step)
        pbar.update(1)
    pbar.close()

    df['dataset']=typee
    df['completions']=kgs
    df['steps']=steps
    df['prompt']=dataset1['prompt']
    df['reference']=dataset1['reference']
    df['correctness']=dataset1['correctness']
    #df.to_parquet('data.parquet')
    df.to_parquet(output_dir+'kg.parquet')

if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--d', '-d', type=str, default='rog-webqsp')
    argparser.add_argument('--split', type=str, default='train')
    argparser.add_argument('--output_path', type=str, default='dataset/select')
    
    args = argparser.parse_args()

    gen_eva(args)
