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
def llm_gen(kg):
    prompt='''The knowledge graph path is '''+ kg+\
    '''
    Please generate chains of thought based on the knowledge graph path step by step. 
    Here are an example for chains of thought, please provide the chains of thought according to the example format :
    Step 1: Remove the parentheses by distributing the negative sign inside them.\nFirst, apply the distributive property to remove the parentheses:\n$$-(4-2x-8x^2)=(-1)(4)+(-1)(-2x)+(-1)(-8x^2)=-4+2x+8x^2.$$Therefore, the given expression becomes:\n$$2x+8x^2+9-4+2x+8x^2.$$
    Step 2: Combine like terms.\nNext, group together the like terms (terms with the same power of $x$):\n- The constants $9$ and $-4$ combine, giving us $9-4=5$.\n- The $8x^2$ terms combine, giving us $8x^2+8x^2=16x^2$.\n- The $2x$ and $2x$ terms also combine, giving us $2x+2x=4x$. The expression now is $16x^2+4x+5.
    Step 3: The final answer is $\\boxed{16x^2+4x+5}$
    Only return the chains of thought.'''
    model="deepseek"
    ans=query(prompt, model)
    return ans

def gen_eva(args):
    dataset1 = load_dataset('parquet', data_files='./dataset/datakg2.parquet', split=args.split)
    output_dir = os.path.join('dataset/kgcotcot')
    dataset = dataset1.to_pandas()
    df = pd.DataFrame()
    typee=[]
    cots=[]
    steps=[]  

    pbar = tqdm(total=len(dataset),desc='generate')
    for i in range(len(dataset)):
        q=dataset.loc[i,'prompt']
        a=dataset.loc[i,'reference']
        typee.append('cot')
        kgs=dataset.loc[i,'completions']
        
        for kg in kgs:
            cot=[]
            step=[]
            aaaa=0
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen(kg)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            cot.append(ans)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)

        cots.append(cot)
        steps.append(step)
        pbar.update(1)
    pbar.close()
    
    df['prompt']=dataset1['prompt']
    df['reference']=dataset1['reference']
    df['correctness']=dataset1['correctness']

    df['dataset']=typee
    df['completions']=cots
    df['steps']=steps
    #df.to_parquet('data.parquet')
    df.to_parquet(output_dir+'cot.parquet')

if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--d', '-d', type=str, default='rog-webqsp')
    argparser.add_argument('--split', type=str, default='train')
    argparser.add_argument('--output_path', type=str, default='dataset/select')
    
    args = argparser.parse_args()

    gen_eva(args)
