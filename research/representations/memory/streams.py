"""Remote public corpora. Keep the real splits, no supporting facts as inputs."""
import hashlib
import io
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

BABIS = (
    ("https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz",
     "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"),
)
WIKI = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/")


def download(url, filename, digest=None):
    path = Path(filename)
    if not path.is_file():
        with urlopen(url) as r:
            raw = r.read()
    else:
        raw = path.read_bytes()
    seen = hashlib.sha256(raw).hexdigest()
    if digest is not None and seen != digest:
        raise ValueError("archive digest differs from " + url)
    if not path.is_file():
        path.write_bytes(raw)
    print("DATA", url, len(raw), seen, flush=True)
    return raw


def read_questions(lines):
    story, serial = [], -1
    for raw in lines:
        number, text = raw.decode("utf-8").strip().split(" ", 1)
        if int(number) == 1:
            story = []
            serial += 1
        fields = text.split("\t")
        # preserve case, lexical identity, and punctuation; never feed line ids
        words = re.findall(r"\w+|[^\s\w]", fields[0])
        if len(fields) == 1:
            story.extend(words)
        else:
            yield tuple(story + words), fields[1], serial


def babi(tasks, variant="en-10k", root="/tmp", splits=("train", "test")):
    # Return current questions with all previous statements, no previous
    # answers nor support ids. Training vocabulary is strictly train-only.
    errors = []
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or "train" not in splits:
        raise ValueError("unique task ids and a training split required")
    for url, digest in BABIS:
        try:
            out = {split: [] for split in splits}
            archive = download(url, Path(root)/url.rsplit("/", 1)[-1], digest)
            files = set()
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
                for f in tf:
                    if not f.isfile() or Path(f.name).parent.name != variant:
                        continue
                    m = re.fullmatch(r"qa(\d+)_.+_(train|valid|test)\.txt", Path(f.name).name)
                    if not m:
                        continue
                    task, split = int(m[1]), m[2]
                    if task not in tasks or split not in splits:
                        continue
                    if (task, split) in files:
                        raise ValueError("duplicate corpus member")
                    files.add((task, split))
                    out[split].extend((x, y, task, episode) for x, y, episode in read_questions(tf.extractfile(f)))
            if len(files) != len(tasks)*len(splits):
                raise ValueError(f"missing files for {variant}, found {sorted(files)}")
        except Exception as exc:
            errors.append((url, repr(exc)))
            print("SOURCE_UNAVAILABLE", url, repr(exc), flush=True)
            continue
        # Hold out the last tenth of the training stories, as a development
        # partition. Never split different questions on the same story.
        if "valid" not in splits:
            sizes = {task: 1+max(e for _,_,t,e in out["train"] if t==task) for task in tasks}
            rows = out.pop("train")
            out["train"], out["valid"] = [], []
            for x,y,t,e in rows:
                out["train" if 10*e < 9*sizes[t] else "valid"].append((x,y,t,e))
        words = sorted({w for x, y, _, _ in out["train"] for w in (*x, y)})
        vocab = ["<pad>", "<unk>"] + words
        idx = {w: i for i, w in enumerate(vocab)}
        return vocab, {split: [([idx.get(w,1) for w in x], idx.get(y,1), task)
                               for x,y,task,_ in rows] for split, rows in out.items()}
    raise RuntimeError(errors)


def wiki(split, root="/tmp"):
    import pyarrow.parquet as pq
    fn = split+"-00000-of-00001.parquet"
    raw = download(WIKI+fn, Path(root)/("wt2raw-"+fn))
    texts = pq.read_table(io.BytesIO(raw), columns=["text"])["text"].to_pylist()
    return "".join(texts).encode("utf-8")


if __name__ == "__main__":
    import sys
    tasks = tuple(map(int, sys.argv[1:]))
    try:
        vocab, records = babi(tasks)
        print("TRAIN_VOCAB_SIZE", len(vocab))
        for s, rows in records.items():
            for task in tasks:
                n = [len(x) for x,y,t in rows if t == task]
                print("QUESTIONS", s, task, len(n), sum(n), min(n), max(n),
                      "unknown targets", sum(y == 1 for _,y,t in rows if t == task))
    finally:
        for s in ("train", "validation", "test"):
            print("WIKI_BYTES", s, len(wiki(s)), flush=True)
    print("SPLITS_OK")
