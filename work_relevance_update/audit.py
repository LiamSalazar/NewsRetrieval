import csv,collections,math,hashlib,json
from pathlib import Path
R=lambda p:list(csv.DictReader(open(p,encoding='utf-8-sig'),delimiter='\t'))
needs=['trade','energy','football','cricket','surveillance']; before=R('data/relevance_update_2026/qrels.tsv');after=R('data/qrels.tsv');assert after[:len(before)]==before and len(after)==306
prev=R('data/relevance_update_2026/pool_human_review.tsv');review=R('data/pool_human_review.tsv');assert review[:len(prev)]==prev;rm={(r['need_id'],r['document_id']):int(r['proposed_relevance']) for r in review};assert len(rm)==len(review)
q=collections.defaultdict(dict)
for r in after: assert r['document_id'] not in q[r['query_id']];q[r['query_id']][r['document_id']]=int(r['relevance'])
for i in (1,4,7,10,13):assert q[f'Q{i:02d}']==q[f'Q{i+1:02d}']==q[f'Q{i+2:02d}']
rank=R('results/rankings_all_configurations.tsv');semantic=R('results/stage3/embeddings_rankings.tsv');pairs={(r['query_id'],r['document_id']) for r in rank+semantic};assert len(pairs)==774
assert all((needs[(int(qid[1:])-1)//3],d) in rm for qid,d in pairs)
g=collections.defaultdict(list)
for r in rank:g[(r['configuration'],r['query_id'])].append(r)
for r in R('results/metrics_by_query_configuration.tsv'):
 qid=r['query_id'];rs=sorted(g[(r['configuration'],qid)],key=lambda x:int(x['rank']));grades=[q[qid].get(x['document_id'],0) for x in rs];hits=sum(x>0 for x in grades);p=hits/10;rec=hits/len(q[qid]);f=2*p*rec/(p+rec) if p+rec else 0;rr=next((1/i for i,x in enumerate(grades,1) if x),0);dcg=sum((2**x-1)/math.log2(i+1) for i,x in enumerate(grades,1));ideal=sorted(q[qid].values(),reverse=True)[:10];idcg=sum((2**x-1)/math.log2(i+1) for i,x in enumerate(ideal,1));
 for k,v in zip(('precision@10','recall@10','f1@10','mrr','ndcg@10'),(p,rec,f,rr,dcg/idcg)):assert math.isclose(float(r[k]),v,abs_tol=1e-12),(qid,k)
meta=json.load(open('results/stage3/embedding_metadata.json'));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha('results/stage3/document_embeddings.npy')==meta['matrix_sha256'];print('774 pares cubiertos; 180 métricas verificadas independientemente; embeddings coinciden con hash histórico.')
