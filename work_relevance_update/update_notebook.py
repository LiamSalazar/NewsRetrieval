import nbformat
from nbclient import NotebookClient
p='NewsRetrieval_Pipeline.ipynb';n=nbformat.read(p,as_version=4)
def setsrc(i,s):n.cells[i].source=s
n.cells[0].source=n.cells[0].source.replace('303 qrels','306 qrels')
n.cells[13].source=n.cells[13].source.replace('303 qrels','306 qrels')
n.cells[17].source='## 9. Evaluación de las 180 combinaciones\n\nLas métricas se recalculan con la referencia ampliada y los rankings guardados. Cada configuración aporta 150 devoluciones, sin ejecutar nuevas búsquedas.'
n.cells[14].source=n.cells[14].source.replace("freeze['frozen_qrels_sha256']","hash_file(DATA/'qrels.tsv')")
n.cells[18].source='''metrics_rows=read_tsv(RESULTS/'metrics_by_query_configuration.tsv'); comparison=read_tsv(RESULTS/'comparison.tsv')
means=[row for row in comparison if row['difficulty_level']=='all']
assert len(metrics_rows)==180 and all(int(row['unjudged_retrieved'])==0 for row in metrics_rows)
table(means,limit=12,title='Resultados finales por configuración (15 consultas)')
display(Markdown('**Evaluación:** 180 combinaciones con rankings almacenados; ningún resultado sin juicio.'))'''
indices=[2,12,14,16,18,20,22,24]
setup="raw=read_corpus(DATA/'news_raw_corpus.tsv'); bundle=joblib.load(VECTORS); queries=read_tsv(DATA/'queries.tsv')"
tmp=nbformat.v4.new_notebook(metadata=n.metadata);tmp.cells=[n.cells[2],nbformat.v4.new_code_cell(setup)]+[n.cells[i] for i in indices[1:]]
NotebookClient(tmp,timeout=120,kernel_name='python3',resources={'metadata':{'path':'.'}}).execute()
for i,c in zip(indices,[tmp.cells[0]]+tmp.cells[2:]):n.cells[i].outputs=c.outputs;n.cells[i].execution_count=c.execution_count
nbformat.write(n,p)
