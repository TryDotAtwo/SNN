from shared_symbol_template import solve as exact
def solve(instances,deadline=None):
 r=exact(instances,deadline=deadline,solutions=0)
 return dict(complete=r['status']!='unresolved',template=r['template'])
