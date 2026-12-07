from collections import defaultdict
from pathlib import Path
import csv,joblib
import evaluation as e
from stage3.common import read_tsv,write_tsv,load_corpus,ROOT
from stage3.audit import rankings,LEXICAL
from stage3.evaluate_retrieval import tables,SEMANTIC
from stage3 import analyze_cases

def write(path,rows):
 with open(path,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
queries,qrels=e.load_benchmark();review=e._load_review_map(); evidence=e._load_positive_evidence(); ranks=read_tsv(ROOT/'results/rankings_all_configurations.tsv');groups=defaultdict(list)
for r in ranks:groups[(r['configuration'],r['query_id'])].append(r)
old=read_tsv(ROOT/'results/metrics_by_query_configuration.tsv');new=[];judgments=[]
for row in old:
 key=(row['configuration'],row['query_id']); top=sorted(groups[key],key=lambda x:int(x['rank']));assert len(top)==10
 details=e.calculate_metric_details([r['document_id'] for r in top],qrels[key[1]]); unjudged=0
 for rank in top:
  rank['zero_similarity']=int(rank['zero_similarity']); d=rank['document_id']; audit=review.get((e.NEED_BY_QUERY[key[1]],d)); assert audit is not None
  grade=audit['grade'];assert qrels[key[1]].get(d,0)==grade
  source=evidence.get((key[1],d));status=(source['validation_status'] if source else 'negativo_confirmado_revision_semantica_delegada');ev=(source['evidence'] if source else audit['evidence'])
  judgments.append({**rank,'relevance_grade':grade,'judgment_status':status,'is_relevant':int(grade>0),'retrieval_outcome':'relevant' if grade else 'irrelevant_confirmed','evidence':ev})
 row.update({k:details[k] for k in ('relevant_retrieved','irrelevant_retrieved','total_relevant_reference','first_relevant_rank',*e.METRICS)});row['unjudged_retrieved']=0;new.append(row)
write('results/metrics_by_query_configuration.tsv',new); e.write_metrics_by_configuration();write('results/retrieval_judgments.tsv',judgments)
comparison=[]
for field,ng,rep in e.CONFIGURATIONS:
 name=f'{field}_{ng}_{rep}'; cr=[r for r in new if r['configuration']==name]
 for level in ('1','2','3','all'):
  subset=cr if level=='all' else [r for r in cr if r['difficulty_level']==level]
  row={'configuration':name,'difficulty_level':level,'query_count':len(subset),'retrieved_results':len(subset)*10}
  for k in ['relevant_retrieved','irrelevant_retrieved','unjudged_retrieved','zero_similarity_results']:row[k]=sum(int(r[k]) for r in subset)
  row.update(e._mean(subset,e.METRICS));comparison.append(row)
write('results/comparison.tsv',comparison)
base=[r.copy() for r in new if r['configuration']==e.MAIN_CONFIGURATION]; mean={'query_id':'MEAN','difficulty_level':'all','configuration':e.MAIN_CONFIGURATION,'field':'body','ngram':1,'representation':'tfidf',**e._mean(base,['relevant_retrieved','irrelevant_retrieved','unjudged_retrieved','total_relevant_reference','zero_similarity_results','first_relevant_rank',*e.METRICS])};write('results/metrics.tsv',base+[mean]); e._write_figures(Path('results'),comparison)
bundle=joblib.load('results/vectors.joblib');e._write_report_data(Path('results'),bundle,queries,qrels,new,comparison,judgments)
docs=load_corpus();lex=rankings(read_tsv(ROOT/'results/rankings.tsv'),queries,docs);sem=rankings(read_tsv(ROOT/'results/stage3/embeddings_rankings.tsv'),queries,docs);models={LEXICAL:lex,SEMANTIC:sem};comp,avg,cov=tables(queries,qrels,models);write_tsv(ROOT/'results/stage3/retrieval_comparison.tsv',comp);write_tsv(ROOT/'results/stage3/retrieval_averages.tsv',avg);write_tsv(ROOT/'results/stage3/retrieval_qrels_coverage.tsv',cov)
evid=[]
for q in queries:
 for model,gs in models.items():
  for r in gs[q['query_id']]:
   d=docs[r['document_id']]; doc_id=r['document_id']; grade=qrels[q['query_id']].get(doc_id)
   if grade is None:
    audit=review.get((e.NEED_BY_QUERY[q['query_id']],doc_id))
    if audit is None: raise ValueError(f"Resultado sin juicio explícito: {q['query_id']}/{doc_id}")
    grade=audit['grade']
   evid.append(dict(query_id=q['query_id'],query=q['query'],model=model,rank=r['rank'],document_id=doc_id,score=r['score'],qrel_grade=grade,title=d['title'],excerpt=d['description/body'][:300]))
write_tsv(ROOT/'results/stage3/retrieval_ranked_evidence.tsv',evid)
print('winner',max([r for r in comparison if r['difficulty_level']=='all'],key=lambda r:r['ndcg@10'])['configuration']);print('global',avg[:3])
