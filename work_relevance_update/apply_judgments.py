import csv,collections,hashlib
from pathlib import Path
root=Path('.')
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def append(p,rows):
 with open(p,encoding='utf-8-sig',newline='') as f:fields=csv.DictReader(f,delimiter='\t').fieldnames
 with open(p,'a',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writerows(rows)
rows=read('data/relevance_update_2026/judgments_agent.tsv'); assert len(rows)==39 and len({(r['need_id'],r['document_id']) for r in rows})==39
needs=['trade','energy','football','cricket','surveillance']; corpus={r['id']:r for r in read('data/news_raw_corpus.tsv')}; previous={(r['need_id'],r['document_id']) for r in read('data/pool_human_review.tsv')}; assert not previous & {(r['need_id'],r['document_id']) for r in rows}
review=[];qrels=[];evidence=[]
for r in rows:
 n=r['need_id'];d=corpus[r['document_id']];grade=int(r['relevance']);assert grade in (0,1,2)
 review.append(dict(need_id=n,document_id=d['id'],title=d['title'],excerpt=d['description/body'],url=d['url'],previous_relevance='sin_juzgar',proposed_relevance=grade,justification=r['justification'],confidence='alta',review_status='segunda_revision_analitica_agente_sin_aprobacion_humana'))
 if grade:
  i=needs.index(n)*3+1
  for j in range(i,i+3):
   qid=f'Q{j:02d}';qrels.append(dict(query_id=qid,document_id=d['id'],relevance=grade));evidence.append(dict(query_id=qid,document_id=d['id'],relevance=grade,validation_status='segunda_revision_analitica_agente_sin_aprobacion_humana',evidence=r['justification']))
append('data/pool_human_review.tsv',review);append('data/qrels.tsv',qrels);append('data/qrels_validation_evidence.tsv',evidence)
print('Nuevos juicios por necesidad:',collections.Counter(r['relevance'] for r in rows),'positivos propagados:',len(qrels))
