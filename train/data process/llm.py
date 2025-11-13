from openai import OpenAI

def query(prompt, model):
    key = 'EMPTY'
    base_url = ""  # host:post/v1
    client = OpenAI(api_key=key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,     
        messages=[{"role": "user",
                   "content": prompt},
                  ]
    )
    answer = resp.choices[0].message.content
    return answer.strip()

'''question='where is jamarcus russell from'
prompt='Here is a question. Please generate an answer for it step by step. \
Then follow the example to convert each sentence in the answer into a triplet. \
Here are some examples of sentences converted into triples.\
\
sentence: The Cayman Islands was affected by the cyclone known as Hurricane Paloma.\
triplet: Cayman Islands, meteorology.cyclone_affected_area.cyclones, Hurricane Paloma\
\
sentence: Alexander Bustamante was born in Hanover Parish.\
triplet: Hanover Parish, location.location.people_born_here, Alexander Bustamante\
\
Answer the question and convert the answer into triplets following the examples. Only return the triplets. \
The question is'+ question
prompt=question
model="deepseek"
print(query(prompt, model))'''

