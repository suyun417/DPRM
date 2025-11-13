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
def llm_gen(q):
    prompt='''The question is '''+ q+\
    '''
    Please generate chains of thought for the question step by step. 
    Here are an example for chains of thought, please provide the chains of thought according to the example format :
    Step 1: Remove the parentheses by distributing the negative sign inside them.\nFirst, apply the distributive property to remove the parentheses:\n$$-(4-2x-8x^2)=(-1)(4)+(-1)(-2x)+(-1)(-8x^2)=-4+2x+8x^2.$$Therefore, the given expression becomes:\n$$2x+8x^2+9-4+2x+8x^2.$$
    Step 2: Combine like terms.\nNext, group together the like terms (terms with the same power of $x$):\n- The constants $9$ and $-4$ combine, giving us $9-4=5$.\n- The $8x^2$ terms combine, giving us $8x^2+8x^2=16x^2$.\n- The $2x$ and $2x$ terms also combine, giving us $2x+2x=4x$. The expression now is $16x^2+4x+5.
    Step 3: The final answer is $\\boxed{16x^2+4x+5}$
    Only return the chains of thought.'''
    model="deepseek"
    ans=query(prompt, model)
    return ans

def llm_gen_t(q,a):
    a=','.join(a)
    prompt='''The question is '''+ q+'''The answer is '''+ a+\
    '''
    Please generate chains of thought for the question to the answer step by step.
    Here are an example for chains of thought, please provide the chains of thought according to the example format:
    Step 1: Remove the parentheses by distributing the negative sign inside them.\nFirst, apply the distributive property to remove the parentheses:\n$$-(4-2x-8x^2)=(-1)(4)+(-1)(-2x)+(-1)(-8x^2)=-4+2x+8x^2.$$Therefore, the given expression becomes:\n$$2x+8x^2+9-4+2x+8x^2.$$
    Step 2: Combine like terms.\nNext, group together the like terms (terms with the same power of $x$):\n- The constants $9$ and $-4$ combine, giving us $9-4=5$.\n- The $8x^2$ terms combine, giving us $8x^2+8x^2=16x^2$.\n- The $2x$ and $2x$ terms also combine, giving us $2x+2x=4x$. The expression now is $16x^2+4x+5.
    Step 3: The final answer is $\\boxed{16x^2+4x+5}$
    
    Only return the chains of thought.
    '''
    model="deepseek"
    ans=query(prompt, model)
    return ans

def llm_gen_f(q):
    prompt='''The question is '''+ q+\
    '''
    Please generate chains of thought for the question step by step.
    Then please replace some entities or relationships in the chains of thought with similar erroneous content, or add or delete some steps in the chains of thought.
    Here are an example for chains of thought, please provide the chains of thought according to the example format:
    Step 1: Remove the parentheses by distributing the negative sign inside them.\nFirst, apply the distributive property to remove the parentheses:\n$$-(4-2x-8x^2)=(-1)(4)+(-1)(-2x)+(-1)(-8x^2)=-4+2x+8x^2.$$Therefore, the given expression becomes:\n$$2x+8x^2+9-4+2x+8x^2.$$
    Step 2: Combine like terms.\nNext, group together the like terms (terms with the same power of $x$):\n- The constants $9$ and $-4$ combine, giving us $9-4=5$.\n- The $8x^2$ terms combine, giving us $8x^2+8x^2=16x^2$.\n- The $2x$ and $2x$ terms also combine, giving us $2x+2x=4x$. The expression now is $16x^2+4x+5.
    Step 3: The final answer is $\\boxed{16x^2+4x+5}$
    Only return the chains of thought.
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
    output_dir = os.path.join('dataset/datacot')
    dataset = dataset1.to_pandas()
    df = pd.DataFrame()
    question=[]
    answer=[]
    typee=[]
    cots=[]
    correctness=[]
    steps=[]  

    pbar = tqdm(total=len(dataset),desc='generate')
    for i in range(len(dataset)):
        q=dataset.loc[i,'question']
        question.append(q)
        a=dataset.loc[i,'answer']
        answer.append(a)
        typee.append('cot')

        flag=0
        cot=[]
        corr=[]
        step=[]
        numt=0
        numf=0
        for i in range(8):
            ans=''
            aaaa=0
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen(q)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=judge(ans,a)
            if ff==True: numt=numt+1
            else: numf=numf+1
            cot.append(ans)
            corr.append(ff)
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
                try: ans=llm_gen_t(q,a)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=True
            cot.append(ans)
            corr.append(ff)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)
        
        if numf==0: 
            ans=''
            aaaa=0
            while(1):
                aaaa=aaaa+1
                try: ans=llm_gen_f(q)
                except Exception as e:
                    traceback.print_exc()
                if len(ans)!=0: break
                if aaaa>10: break
            ans11=ans.split('</think>')
            ans=ans11[len(ans11)-1]
            #print(ans)
            ff=False
            cot.append(ans)
            corr.append(ff)
            ans1=ans.split('\n')
            ans1=[x for x in ans1 if any(char.isdigit() for char in x)]
            if len(ans1)==0: ans1=ans.split('\n')
            ans1=[x for x in ans1 if x!='']
            step.append(ans1)
            #print(step)
        

        cots.append(cot)
        correctness.append(corr)
        steps.append(step)
        pbar.update(1)
    pbar.close()

    df['prompt']=question
    df['reference']=answer
    df['dataset']=typee
    df['completions']=cots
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
