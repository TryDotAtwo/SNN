"""Official public-domain corpus + licensed lemma metadata; gold forms never emitted."""
from pathlib import Path
import hashlib,json,re,unicodedata,time
import httpx
PG='https://www.gutenberg.org/cache/epub/5881/pg5881.txt'
REV='b9655efb0e5ce0f99809badaa7f4e93017ab8430'
GOLD=f'https://raw.githubusercontent.com/unimorph/spa/{REV}/spa'
def sha(x):return hashlib.sha256(x).hexdigest()
def norm(s):return unicodedata.normalize('NFC',s).casefold()
def tokenize(s):return re.findall(r'[^\W\d_]+',norm(s),flags=re.UNICODE)
def main():
 t=time.monotonic()
 with httpx.Client(follow_redirects=True,timeout=60.)as c:
  r=c.get(PG);r.raise_for_status();corpus=r.content
  r=c.get(GOLD);r.raise_for_status();gold=r.content
 # Gutenberg wrapper only; fail if expected boundaries not found.
 s=corpus.decode('utf-8-sig');a=re.search(r'^\*\*\* START OF .*?\*\*\*\s*$',s,re.M);b=re.search(r'^\*\*\* END OF .*?\*\*\*\s*$',s,re.M)
 assert a and b and a.end()<b.start();body=s[a.end():b.start()];tokens=tokenize(body);assert tokens
 Path('phase121_morph_tokens.txt').write_text('\n'.join(tokens)+'\n')
 from collections import Counter
 counts=Counter(tokens);Path('phase121_morph_vocab.tsv').write_text(''.join(f'{w}\t{n}\n'for w,n in sorted(counts.items())))
 # Evaluator-only lemma metadata extraction; never expose gold form or slots.
 lem=set();bad=0;vrows=0
 for line in gold.decode('utf-8-sig').splitlines():
  if not line.strip():continue
  q=line.split('\t')
  if len(q)!=3:bad+=1;continue
  if 'V' in q[2].split(';'):
   lem.add(norm(q[0].strip()));vrows+=1
 lem=sorted((x for x in lem if x),key=lambda x:(sha(x.encode('utf-8')),x));cut=len(lem)//2;assert cut>0
 Path('phase121_morph_train_lemmas.txt').write_text('\n'.join(lem[:cut])+'\n')
 Path('phase121_morph_heldout_lemmas.txt').write_text('\n'.join(lem[cut:])+'\n')
 # Gold sealed to evaluator path until model/evaluator freeze; no stdout body.
 Path('phase121_morph_gold_evaluator_only.tsv').write_bytes(gold)
 meta={'scope':'official public-domain PG5881 raw corpus and licensed UniMorph lemma-name-only source split, no learner gold labels','corpus_url':PG,'corpus_sha':sha(corpus),'corpus_bytes':len(corpus),'body_chars':len(body),'gold_url':GOLD,'gold_sha':sha(gold),'gold_bytes':len(gold),'gold_v_rows':vrows,'malformed_rows':bad,'tokens':len(tokens),'vocab':len(counts),'lemmas':len(lem),'train_names':cut,'heldout_names':len(lem)-cut,'source_lemma_attested':sum(x in counts for x in lem[:cut]),'token_sha':sha(Path('phase121_morph_tokens.txt').read_bytes()),'vocab_sha':sha(Path('phase121_morph_vocab.tsv').read_bytes()),'train_lemma_sha':sha(Path('phase121_morph_train_lemmas.txt').read_bytes()),'heldout_lemma_sha':sha(Path('phase121_morph_heldout_lemmas.txt').read_bytes()),'protocol_sha':sha(Path('phase121_morph_protocol.md').read_bytes()),'seconds':time.monotonic()-t}
 Path('phase121_morph_meta.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':main()
