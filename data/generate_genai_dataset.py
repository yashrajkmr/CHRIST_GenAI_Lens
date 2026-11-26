import csv
import random
from datetime import date, timedelta
from pathlib import Path

rng = random.Random(2647258)
programmes = ['BCA','MCA','BSc','MSc','BCom','MCom','BBA','MBA','Other']
tools = ['ChatGPT','Gemini','Microsoft Copilot','Claude','Perplexity','Other']
purposes = ['Concept learning','Coding / debugging','Exam preparation','Assignments','Research / writing','Other']
freqs = ['Daily','Several times a week','Once a week','Rarely']
verifications = ['Always','Often','Sometimes','Rarely','Never']
tech = {'BCA','MCA','BSc','MSc'}
start = date(2026,1,1)
end = date(2026,11,26)
span = (end-start).days
columns = ['response_id','date','programme','tool','purpose','frequency','usefulness','verification']
rows = []
for i in range(39600):
    day = start + timedelta(days=rng.choices(range(span+1), weights=[0.75 + j/span for j in range(span+1)])[0])
    p = rng.choices(programmes, [15,18,13,8,14,6,12,9,5])[0]
    ai = rng.random() < (0.88 if p in tech else 0.76)
    if not ai:
        t, purpose, freq, rating, verify = 'None','Not applicable','Never','','Not applicable'
    else:
        freq = rng.choices(freqs,[39,34,18,9] if p in tech else [28,34,25,13])[0]
        t = rng.choices(tools,[46,20,18,7,6,3] if p in tech else [46,26,7,7,10,4])[0]
        purpose = rng.choices(purposes,[19,34,17,13,13,4] if p in tech else [22,5,23,23,22,5])[0]
        fw = {'Daily':[2,6,18,40,34],'Several times a week':[4,9,25,39,23],'Once a week':[7,15,32,32,14],'Rarely':[12,22,34,23,9]}
        rating = rng.choices(range(1,6),fw[freq])[0]
        verify = rng.choices(verifications,[15,38,29,12,6] if purpose in {'Coding / debugging','Research / writing'} else [10,29,34,18,9])[0]
    rows.append([f'SYN-{i+1:05d}',day.isoformat(),p,t,purpose,freq,rating,verify])

# Reserve disjoint original rows for anomaly categories; copy duplicates only from untouched rows.
indices = list(range(len(rows)))
rng.shuffle(indices)
def take(n):
    result = indices[:n]
    del indices[:n]
    return result
# Always make a meaningful field missing (not the expected non-user rating).
for i in take(240):
    row=rows[i]
    options=[2,5] if row[5]=='Never' else [2,3,4,5,6,7]
    row[rng.choice(options)]=''
# Preserve category identity when introducing formatting differences.
for i in take(260):
    row=rows[i]
    col=rng.choice([2,3,4,5,7])
    row[col]=' '+str(row[col]).lower()+' '
for i in take(180):
    row=rows[i]
    y,m,d=row[1].split('-')
    row[1]=rng.choice([f'{d}-{m}-{y}',f'{y}/{m}/{d}'])
# Sample only AI users from untouched records for invalid ratings.
ai_indices=[i for i in indices if rows[i][5]!='Never']
chosen=rng.sample(ai_indices,120)
for i in chosen:
    rows[i][6]=rng.choice([0,6,9,'five'])
indices=[i for i in indices if i not in set(chosen)]
for i in take(100):
    row=rows[i]
    if row[5]=='Never':
        row[3]='ChatGPT'; row[4]='Assignments'; row[6]=4; row[7]='Often'
    else:
        row[5]='Never'
for i in take(50):
    rows[i][1]=rng.choice(['2027-01-15','2026-02-30','invalid'])
for i in take(50):
    rows[i][2]='Unknown programme'
# Exact duplicate records including ID; distinct people may otherwise have identical answers.
rows.extend(rows[i].copy() for i in rng.sample(indices,400))
rng.shuffle(rows)
path=Path(__file__).with_name('genai_lens_40000_raw_v2.csv')
with path.open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f)
    writer.writerow(columns)
    writer.writerows(rows)
print(f'{path}: {len(rows):,} rows')
