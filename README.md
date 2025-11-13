This code is for the paper "DPRM: A Dual Implicit Process Reward Model in Multi-Hop Question Answering".

The datasets can be downloded from huggingface. (https://huggingface.co/datasets/rmanluo/RoG-webqsp; https://huggingface.co/datasets/rmanluo/RoG-cwq) 

## Try DPRM

### 1) Data Preprocessing
```
cd train/data process
python generate-data.py -d [dataset name]     #generate cot
python generate-data2.py -d [dataset name]     #generate kg
python generate-cotkg.py -d [dataset name]     #transform cot to kg
python generate-kgcot.py -d [dataset name]     #transform kg to cot

```

### 2) Training
```
cd train/train/tasks
bash run_dpo.sh
```
We train PRMs following OpenRLHF. The specific training parameter settings can be found in Appendix B.

### 3) Reasoning
```
cd reasoning
python gen-real.py -d [dataset name]

```
You need to change the **key** in llm.py to your own api_key.
The gen-base.py is for the baselines. The gen-bon.py and gen-bon1.py are for the ablation study.