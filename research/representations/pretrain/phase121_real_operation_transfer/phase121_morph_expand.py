from pathlib import Path
import hashlib,json,re,unicodedata,time,zipfile,io
import httpx
URL='https://ebible.org/Scriptures/spaRV1909_readaloud.zip'
def sha(x):return hashlib.sha256(x).hexdigest()
def norm(s):return unicodedata.normalize('NFC',s).casefold()
def tokenize(s):return re.findall(r'[^\W\d_]+',norm(s),flags=re.UNICODE)
def main():
 t=time.monotonic()
 with httpx.Client(follow_redirects=True,timeout=60.)as c:r=c.get(URL);r.raise_for_status();data=r.content
 z=zipfile.ZipFile(io.BytesIO(data));files=[x for x in z.infolist()if not x.is_dir() and x.filename.lower().endswith('.txt') and not x.filename.startswith('spaRV1909_000_000_')]
 assert files
 # The provider designates this archive canon-only chapter text; omit
 # non-chapter archive metadata by extension+chapter-path contract.
 print({'zip_bytes':len(data),'text_files':len(files),'first_names':[x.filename for x in files[:3]],'last_names':[x.filename for x in files[-3:]],'uncompressed_bytes':sum(x.file_size for x in files)},flush=True)
 tokens=[]
 for x in sorted(files,key=lambda x:x.filename):tokens.extend(tokenize(z.read(x).decode('utf-8-sig')))
 from collections import Counter
 v=Counter(tokens);source=Path('phase121_morph_train_lemmas.txt').read_text().splitlines()
 Path('phase121_morph_full_tokens.txt').write_text('\n'.join(tokens)+'\n')
 Path('phase121_morph_full_vocab.tsv').write_text(''.join(f'{w}\t{n}\n'for w,n in sorted(v.items())))
 original=json.load(open('phase121_morph_meta.json'));out={'scope':'expanded full same public-domain translation, chosen on source coverage before fit/heldout access','url':URL,'archive_sha':sha(data),'archive_bytes':len(data),'chapter_text_files':len(files),'tokens':len(tokens),'vocab':len(v),'source_lemma_attested':sum(w in v for w in source),'source_names':len(source),'source_lemma_sha':original['train_lemma_sha'],'heldout_lemma_sha':original['heldout_lemma_sha'],'gold_sha':original['gold_sha'],'token_sha':sha(Path('phase121_morph_full_tokens.txt').read_bytes()),'vocab_sha':sha(Path('phase121_morph_full_vocab.tsv').read_bytes()),'protocol_sha':sha(Path('phase121_morph_protocol.md').read_bytes()),'seconds':time.monotonic()-t}
 Path('phase121_morph_full_meta.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':main()
