"""Apply the identical prefix availability test to the separately trained typed writer."""
import base64,json,sys
from natural_graph_preflight import audit
from typed_writer import events,getsh
def main(docs,affix,typed):
    ds=[base64.b64decode(x) for x in json.load(open(docs))['docs_base64']]
    m=json.load(open(typed));a=json.load(open(affix));sh=getsh(m['shape'])
    print(json.dumps(audit(ds,a,edgefunc=lambda _,d:events(sh,d,a['mask'])),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
