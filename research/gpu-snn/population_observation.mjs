// SPDX-License-Identifier: Apache-2.0
// Population observation for a clocked frame. See observation.md.
// Exact observation test for population sums. Row = target, column = source.
// No sampling distribution or floating-point decomposition is required.
function check(ok, why) { if (!ok) throw new Error(why) }

function checkField(p) {
    check(Number.isSafeInteger(p) && p>=2 && 2*p*p<=Number.MAX_SAFE_INTEGER,
          "twice the squared field size must fit in exact JS integers");
    for (let v=2;v*v<=p;v++) check(p%v!==0,"need a prime");
}
function power(x,e,p) {
    let z=1;
    for (;e>0;e=Math.floor(e/2)) {
        if (e%2) z=z*x%p;
        x=x*x%p;
    }
    return z;
}
function shapes(n, edges) {
    check(Number.isSafeInteger(n) && n>0,"positive size");
    const degree=Array(n).fill(0);
    for (const [u,v] of edges) {
        for (const i of [u,v])
            check(Number.isSafeInteger(i) && 0<=i && i<n,"endpoint");
        degree[v]++;
    }
    return degree.reduce((a,b)=>Math.max(a,b),0);
}

// Recover the shift assignment of Model::sender. The legacy graph has
// reciprocal pairs. Blocks only define a partition, not a solver choice.
function lift(n, edges, blocks) {
    shapes(n,edges);
    check(Number.isSafeInteger(blocks) && blocks>0 && blocks<=n && Number.isSafeInteger(n*blocks),"block count");
    const owner=Array.from({length:n},(_,i)=>Math.floor(((i+1)*blocks-1)/n));
    const parent=Array.from({length:n},(_,i)=>i);
    function root(i) {
        while (i!==parent[i]) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    }
    const multiplicity=new Map(), groups=new Map();
    for (const [u,v] of edges) {
        const k=u+','+v;
        multiplicity.set(k,(multiplicity.get(k)||0)+1);
        if (u>=v) continue;
        if (owner[u]===owner[v]) parent[root(u)]=root(v);
        else {
            const pair=owner[u]*blocks+owner[v];
            if (!groups.has(pair)) groups.set(pair,[]);
            groups.get(pair).push([u,v]);
        }
    }
    for (const [u,v] of edges) check(multiplicity.get(u+','+v)===multiplicity.get(v+','+u),
                                     "cover rule requires reciprocity");
    const shifted=new Set();
    for (const key of [...groups.keys()].sort((a,b)=>a-b)) {
        const list=groups.get(key);
        if (list.some(([u,v])=>root(u)!==root(v))) {
            for (const [u,v] of list) parent[root(u)]=root(v);
        } else shifted.add(key);
    }
    check(parent.every((_,i)=>root(i)===root(0)),"cover requires connected base");
    return edges.map(([u,v])=>{
        const a=owner[v], b=owner[u];
        const yes=shifted.has(Math.min(a,b)*blocks+Math.max(a,b));
        return [u,v,yes?Math.sign(b-a):0];
    });
}

// Evaluate the voltage matrix at one root in F_p. Repeated arcs add.
// Standard modular elimination with row swaps. No pivot scaling of the
// pivot row, so det = sign(permutation) times product of pivots.
function factor(n, edges, p, z, solve=null) {
    checkField(p);
    shapes(n,edges);
    check(Number.isSafeInteger(z)&&z>=1&&z<p,"nonzero field value");
    const rows=Array.from({length:n},()=>new Uint32Array(n));
    const iz=power(z,p-2,p);
    for (const [u,v,s=0] of edges) {
        check(s===1 || s===-1 || s===0,"need unit shifts or zero");
        rows[v][u]=(rows[v][u]+(s===1?z:s===-1?iz:1))%p;
    }
    const perm=Array.from({length:n},(_,i)=>i);
    let r=0,det=1;
    for (let j=0;j<n;j++) {
        let i=r;
        while (i<n && rows[i][j]===0) i++;
        if (i===n) continue;
        if (i!==r) {
            [rows[r],rows[i]]=[rows[i],rows[r]];
            [perm[r],perm[i]]=[perm[i],perm[r]];
            det=p-det;
        }
        const a=rows[r], inv=power(a[j],p-2,p);
        det=det*a[j]%p;
        for (i=r+1;i<n;i++) {
            const b=rows[i];
            if (!b[j]) continue;
            const c=p-b[j]*inv%p;
            b[j]=p-c; // multiplier in L, never reused as a pivot
            for (let k=j+1;k<n;k++) b[k]=(b[k]+c*a[k])%p;
        }
        r++;
    }
    if (r===n && solve) {
        solve.unit=function(column){
            // P A = L U. The solution is column 'column' of the inverse.
            const x=Uint32Array.from(perm,i=>+(i===column));
            for (let i=0;i<n;i++) {
                const a=rows[i];
                for (let j=0;j<i;j++) x[i]=(x[i]+(p-a[j])*x[j])%p;
            }
            for (let i=n-1;i>=0;i--) {
                const a=rows[i];
                for (let j=i+1;j<n;j++) x[i]=(x[i]+(p-a[j])*x[j])%p;
                x[i]=x[i]*power(a[i],p-2,p)%p;
            }
            return x;
        };
        // Solve the transposed system. A^T = U^T L^T P.
        solve.transpose=function(rhs){
            const x=Uint32Array.from(rhs);
            for (let i=0;i<n;i++) {
                for (let j=0;j<i;j++) x[i]=(x[i]+(p-rows[j][i])*x[j])%p;
                x[i]=x[i]*power(rows[i][i],p-2,p)%p;
            }
            const out=new Uint32Array(n);
            for (let i=n-1;i>=0;i--) {
                for (let j=i+1;j<n;j++) x[i]=(x[i]+(p-rows[j][i])*x[j])%p;
                out[perm[i]]=x[i];
            }
            return out;
        };
    }
    return [r,r===n?det:0];
}

// A singular residue does not imply a singular real matrix. A nonsingular
// residue proves a nonzero integer determinant. A complete set of roots
// is needed for the claim about a cover (see observation.md).
function observe(n, edges, p, sheets) {
    checkField(p);
    const degree=shapes(n,edges);
    const results=[['GRAPH',n,edges.length,degree,edges.filter(e=>e[2]).length,p]];
    const cache=new Map();
    for (const k of sheets) {
        check(Number.isSafeInteger(k) && k>=1,"positive number of sheets");
        let m=k;
        while (m%p===0) m/=p;
        check((p-1)%m===0,"not all required roots lie in this field");
        let d=1, distinct=0;
        for (let z=1;z<p && distinct<m;z++) if (power(z,m,p)===1) {
            if (!cache.has(z)) {
                const f=factor(n,edges,p,z);
                cache.set(z,f);
                results.push(['MODE',z,...f]);
            }
            d=d*cache.get(z)[1]%p;
            distinct++;
        }
        check(distinct===m,"root count");
        // det^p = det in the base field.
        results.push(['COVER',k,m,d]);
    }
    return results;
}

// Synthesis of individual inverse rows by circular modes. This is an
// offline proof, not a way of approximating threshold dynamics by a mode.
// For each generated row we also check w^T A = e_j^T on the expanded arcs.
function dual(n, edges, p) {
    checkField(p);
    const cache=new Map();
    return function(k) {
        check(Number.isSafeInteger(k) && k>=1 && (p-1)%k===0,
              "dual solver requires split, simple roots");
        const roots=[];
        let det=1;
        for (let z=1;z<p && roots.length<k;z++) if (power(z,k,p)===1) {
            if (!cache.has(z)){
                const f={};
                // Transpose of the evaluated matrix: keep the shift.
                const [r,d]=factor(n,edges.map(([u,v,h])=>[v,u,h]),p,z,f);
                if (r!==n) return null;
                cache.set(z,{...f,d});
            }
            roots.push(z);
            det=det*cache.get(z).d%p;
        }
        check(roots.length===k,"incomplete modes");
        function unit(column) {
            const i=column%n, s=Math.floor(column/n);
            const w=new Uint32Array(k*n);
            for (const z of roots) {
                const r=cache.get(z).unit(i);
                for (let t=0;t<k;t++) {
                    const coeff=power(z,(s-t+k)%k,p)*power(k,p-2,p)%p;
                    for (let v=0;v<n;v++) w[t*n+v]=(w[t*n+v]+coeff*r[v])%p;
                }
            }
            return w;
        }
        function inverse(rhs) {
            check(rhs.length===k*n,"aggregate vector size");
            const out=new Uint32Array(n*k), a=new Uint32Array(n);
            for (const z of roots) {
                a.fill(0);
                for (let t=0;t<k;t++) {
                    const coefficient=power(z,(k-t)%k,p);
                    for (let i=0;i<n;i++) a[i]=(a[i]+rhs[t*n+i]*coefficient)%p;
                }
                const x=cache.get(z).transpose(a);
                for (let t=0;t<k;t++) {
                    const coefficient=power(z,t,p)*power(k,p-2,p)%p;
                    for (let i=0;i<n;i++) out[t*n+i]=(out[t*n+i]+x[i]*coefficient)%p;
                }
            }
            return out;
        }
        return {unit,det,inverse};
    }
}

function expand(n, edges, k) {
    return Array.from({length:k},(_,t)=>edges.map(([u,v,h=0])=>
        [((t+h+k)%k)*n+u,t*n+v])).flat();
}

// Test the whole integer box 0..b on each given graph, without enumerating
// its states. "separated" proves that distinct outputs differ in at least
// three positions. "inconclusive" does not assert that a collision exists.
function separate(n, edges, b, p, solve) {
    const degree=shapes(n,edges);
    checkField(p);
    check(n>=2 && Number.isSafeInteger(b) && b>=1, "need two coordinates and a positive bound");
    check(p>2*b && p>b*degree,"field must distinguish zero from any nonzero single-row difference");
    const cap=1+2*b*edges.length;
    check(cap<=2**31-1,"index range");
    if (!solve) return [['INCONCLUSIVE',p]];
    const test=[];
    function projection(j) {
        if (j<test.length) return test[j];
        const w=solve.unit(j), left=new Uint32Array(n);
        for (const [u,v] of edges) left[u]=(left[u]+w[v])%p;
        for (let t=0;t<n;t++) check(left[t]===+(t===j),"bad dual certificate");
        test.push(w);
        return w;
    }

    // Partition a cyclic field axis into B intervals. Floor(x*B/p)
    // can move by at most one bin modulo B when x moves by at most b.
    // B^2 <= cap keeps the directory linear in the candidate count.
    const B=Math.min(Math.floor(Math.sqrt(cap)),Math.floor(p/b));
    const head=new Int32Array(B*B).fill(-1);
    const next=new Int32Array(cap), column=new Int32Array(cap);
    const value=new Uint32Array(cap);
    const count=Array(n).fill(0);
    for (const [u,v] of edges) count[v]++;
    const adjacent=Array.from({length:B},(_,j)=>[...new Set([(j+B-1)%B,j,(j+1)%B])]);
    let used=0, checked=0;
    const x=projection(0), y=projection(1);
    function add(i,v) {
        const bucket=w=>i<0?0:Math.floor((w[i]*v%p)*B/p);
        const a=bucket(x), c=bucket(y);
        for (const l of adjacent[a]) for (const h of adjacent[c]) {
            candidates: for (let q=head[l*B+h];q!==-1;q=next[q]){
                const j=column[q];
                if (i===j) continue; // support one is paired with the origin
                checked++;
                for (let t=0;t<n;t++){
                    const w=projection(t);
                    const d=(w[i]*v+(j===-1?0:w[j]*(p-value[q])))%p;
                    if (d>b && d<p-b) continue candidates;
                }
                return [i,v,j,value[q]];
            }
        }
        const k=a*B+c;
        next[used]=head[k]; head[k]=used;
        column[used]=i; value[used++]=v;
        return null;
    }
    add(-1,0);
    for (let i=0;i<n;i++) for (let d=1;d<=b*count[i];d++) {
        const pair=add(i,d)||add(i,p-d);
        if (pair) return [['INCONCLUSIVE',p,n,...pair]];
    }
    check(used===cap,"incomplete set");
    return [['SEPARATED',p,solve.det,used,B,checked,test.length]];
}

// Any difference of two columns is a legal difference when b>=1.
// Use actual coefficients, including all multiplicities, to find a witness.
function witness(n, edges) {
    shapes(n,edges);
    const columns=Array.from({length:n},()=>new Map());
    for (const [u,v] of edges) {
        const a=columns[u];
        a.set(v,(a.get(v)||0)+1);
    }
    let best=n+1, pair=[], delta=[];
    for (let i=0;i<n;i++) {
        const a=columns[i];
        if (a.size<best) {best=a.size;pair=[i,-1];delta=[...a.keys()]}
        for (let j=0;j<i;j++) {
            const b=columns[j];
            let d=a.size+b.size;
            for (const [k,v] of a) if (b.has(k)) d-=b.get(k)===v?2:1;
            if (d<best) {
                best=d; pair=[i,j];
                delta=[...new Set([...a.keys(),...b.keys()])].filter(k=>a.get(k)!==b.get(k));
            }
        }
    }
    return ['UPPER',best,...pair,...delta.sort((a,b)=>a-b)];
}

// At most one unknown damaged regional SUM. Received numbers must be
// exact integers. A return value certifies a reconstruction in this model,
// not that a physical channel actually obeyed the error limit.
function emit(n, edges, input) {
    const answer=Array(n).fill(0);
    for (const [u,v] of edges) answer[v]+=input[u];
    return answer;
}
function repair(n, edges, b, p, solve, received) {
    checkField(p);
    const degree=shapes(n,edges);
    check(Number.isSafeInteger(b) && b>=1 && p>b*degree && p>2*b && solve,
          "invertible operator and adequate prime required");
    check(received.length===n && received.every(Number.isSafeInteger),"expected integer aggregates");
    const limit=emit(n,edges,Array(n).fill(b));
    // Clipping cannot increase the number of damaged positions.
    const y=Array.from(received,(v,i)=>Math.max(0,Math.min(limit[i],v)));
    const raw=solve.inverse(y);
    const rows=[];
    function row(j) {
        if (!rows[j]) rows[j]=solve.unit(j);
        return rows[j];
    }
    // Enumerate possible locations and correction residues. No change
    // is also legal, including the case where clipping fixed the value.
    let options=[[-1,0]];
    for (let i=0;i<n;i++) {
        let j=0;
        while (!row(j)[i]) { j++;check(j<n,"zero inverse column") }
        const inv=power(row(j)[i],p-2,p);
        // For a change at i, the recovered j-th count has b+1 values.
        // Each determines one residue and hence at most one legal sum.
        for (let value=0;value<=b;value++) {
            const d=(raw[j]+p-value)*inv%p;
            if (d && (y[i]+p-d)%p<=limit[i]) options.push([i,d]);
        }
    }
    // One more dual row costs one solve. Once at most one option is
    // left we can check the full integral answer with one solve instead.
    for (let j=0;j<n && options.length>1;j++) {
        const w=row(j);
        options=options.filter(([i,d])=>(raw[j]+(i<0?0:w[i]*(p-d)))%p<=b);
    }
    let answer=null;
    for (const [i,d] of options) {
        const fixed=y.slice();
        if (i>=0) fixed[i]=(fixed[i]+p-d)%p;
        const x=Array.from(solve.inverse(fixed));
        if (x.some(v=>v>b)) continue;
        const copy=emit(n,edges,x);
        if (!copy.every((v,j)=>v===fixed[j])) continue;
        const changed=[];
        for (let j=0;j<n;j++) if (copy[j]!==received[j]) changed.push(j);
        if (changed.length>1) continue;
        if (answer) check(answer.x.every((v,j)=>x[j]===v),"ambiguous radius-one reconstruction");
        answer={x,changed};
    }
    return answer;
}

function challenge(n, edges, b, p, solve, upper) {
    // Take a genuine close pair if available. The one-coordinate change
    // has a unique source under separation. Splitting four changes 2+2
    // is out of radius one and is ambiguous at radius two.
    if (upper[1]!==4) return ['NO_FOUR_WITNESS'];
    const x=Array(n).fill(0), other=x.slice();
    x[upper[2]]=1;
    if (upper[3]!==-1) other[upper[3]]=1;
    const y=emit(n,edges,x), z=emit(n,edges,other);
    const diff=[];
    for (let j=0;j<n;j++) if (y[j]!==z[j]) diff.push(j);
    check(diff.length===4,"bad upper witness");
    y[diff[0]]=z[diff[0]];
    const good=repair(n,edges,b,p,solve,y);
    check(good && good.x.every((v,j)=>x[j]===v) && good.changed.length===1 &&
          good.changed[0]===diff[0],"single-error recovery");
    y[diff[1]]=z[diff[1]];
    check(!repair(n,edges,b,p,solve,y),"invalid midpoint accepted");
    return ['RECOVERY',diff[0],diff[1],'exact','midpoint_rejected'];
}

// Transcript of the legacy graph input only. Knobs here are not search
// parameters. Use the CSV reader below to supply the observed adjacency.
function originalGraph(n, layout, links, chord, stride, extra, seed, attempts,
                       moreSeed, shortcuts, factor, increment) {
    const rows=Array.from({length:n},()=>new Set());
    const add=(i,j)=>{
        if(i===j || rows[i].has(j))return false;
        rows[i].add(j); rows[j].add(i); return true;
    };
    for(let i=0;i<n;i++){
        for(let s=1;s<=links;s++) add(i,(i+s)%n);
        if(i%stride<extra) add(i,(i+chord)%n);
    }
    let state=seed;
    function sample(){
        state=(Math.imul(state,factor)+increment)>>>0;
        return Math.floor(state*n/2**32);
    }
    for(let i=0;i<attempts;i++) add(sample(),sample());
    state=moreSeed;
    for(let i=0;i<shortcuts;) if(add(sample(),sample())) i++;
    // place_by_closeness. Each block lists the physical neuron counts
    // of its regions before the final repartition.
    const reindex=new Array(n);
    let base=0;
    for(const sizes of layout) {
        const physical=sizes.map((_,i)=>base+i);
        const sums=sizes.map((_,i)=>{
            const source=base+i, queue=[source], dist=new Int32Array(n).fill(-1);
            dist[source]=0;
            for(let t=0;t<queue.length;t++) {
                const u=queue[t];
                for(const v of rows[u]){
                    if(dist[v]===-1){
                        queue.push(v);dist[v]=dist[u]+1;
                    }
                }
            }
            if(queue.length!==n)throw Error("disconnected");
            return dist.reduce((u,v)=>u+v,0);
        });
        const logical=physical.slice().sort((u,v)=>sums[u-base]-sums[v-base]);
        physical.sort((u,v)=>sizes[v-base]-sizes[u-base]);
        for(let i=0;i<sizes.length;i++)reindex[logical[i]]=physical[i];
        base+=sizes.length;
    }
    if(base!==n)throw Error("input size");
    return rows.flatMap((row,i)=>[...row].map(j=>[reindex[i],reindex[j]]));
}

// Read only the numerical inputs used in the legacy generator above.
// No community search is needed; it changes labels, not adjacency.
// This convenience reader is tied to the archived headers. For an
// independently extracted adjacency, pass a CSV instead of --original.
function fixture(g,m) {
    function val(k,s=g){
        const a=s.match(new RegExp(" "+k+" = ([0-9]+);"));
        check(a,"missing archived constant "+k);
        return Number(a[1]);
    }
    const n=val("roi_count"),layout=[];
    for (let block=0;block<val("block_count");block++) {
        const sizes=[];
        for (let w=0;w<val("warps_per_block");w++) {
            const r=w===0 && block<val("triple_blocks")?3:2;
            const groups=val("cuda_groups_per_warp");
            let first=0;
            for (let j=0;j<r;j++){
                const ng=(j===r-1)?groups-first:2*Math.floor(groups/2/r);
                sizes.push(ng*val("cuda_group_cells")+val("tensor_tiles_per_warp")/r*val("tensor_tile_cells"));
                first+=ng;
            }
        }
        layout.push(sizes);
    }
    const edges=originalGraph(n,layout,+g.match(/step <= (\d+)/)[1],+g.match(/roi \+ (\d+)\)/)[1],
        ...g.match(/roi % (\d+) < (\d+)/).slice(1).map(Number),val("seed"),val("random_edge_attempts"),
        val("random_state",m),val("shortcut_count",m),
        ...[...g.matchAll(/std::uint32_t\{(\d+)\}/g)].map(z=>Number(z[1])));
    return {n,edges,lanes:val("matched_portal_lanes",m)};
}

function readGraph(csv) {
    const lines=csv.trim().split(/\r?\n/);
    const names=lines.shift().split(',');
    const a=names.indexOf("src"), b=names.indexOf("dst");
    check(a>=0 && b>=0,"need numeric src and dst");
    return lines.map(line=>{
        const row=line.split(',');
        check(row.length===names.length && /^\d+$/.test(row[a]) && /^\d+$/.test(row[b]),"bad arc");
        return [+row[a],+row[b]];
    });
}

// Run on the archived inputs or an explicitly supplied directed multigraph.
// A positive block count requests the historical connected cover rule.
// With blocks=0 use supplied arcs unchanged and allow one sheet only.
function run(input,n,blocks,lanes,p,q,sheets,received,write) {
    check(Array.isArray(sheets) && sheets.length>0,"supply sheet counts");
    check(Number.isSafeInteger(lanes) && lanes>=1,"portal bound");
    check(blocks!==0 || sheets.every(k=>k===1),"no implicit cover for explicit directed graph");
    const edges=blocks===0?input:lift(n,input,blocks);
    const resolve=dual(n,edges,q);
    if (received!==null) {
        check(sheets.length===1,"one shape per frame");
        const k=sheets[0], solve=resolve(k);
        const result=repair(n*k,expand(n,edges,k),lanes,q,solve,received);
        write(JSON.stringify(result));
        return;
    }
    const out=row=>write(row.join(','));
    observe(n,edges,p,sheets).forEach(out);
    for (const k of sheets) {
        const full=expand(n,edges,k), solve=resolve(k);
        const upper=witness(n*k,full);
        const results=separate(n*k,full,lanes,q,solve);
        out(['SHAPE',k,n*k,lanes]);
        out(upper);
        results.forEach(out);
        if (results[0][0]==='SEPARATED' && upper[1]===4)
            out(challenge(n*k,full,lanes,q,solve,upper));
    }
}

// Usage: node population_observation.mjs (--original|file.csv) N BLOCKS LANES P Q K... [--repair frame.json]
import {readFile} from 'node:fs/promises';
const [path,N,groups,bound,p1,p2,...tail]=process.argv.slice(2);
const n=Number(N), blocks=Number(groups), lanes=Number(bound);
const at=tail.indexOf('--repair');
check(at===-1 || at===tail.length-2,"--repair needs a JSON file as last argument");
const frame=at<0?null:JSON.parse(await readFile(tail[at+1],'utf8'));
check(at<0 || Array.isArray(frame),"expected a JSON array");
const sheets=(at<0?tail:tail.slice(0,at)).map(Number);
let original;
if (path==='--original'){
    const source=file=>readFile(new URL('../../'+file,import.meta.url),'utf8');
    const data=fixture(await source('region_graph.hpp'),await source('region_matched.hpp'));
    check(n===data.n && lanes===data.lanes,"archived input dimensions differ");
    original=data.edges;
} else original=readGraph(await readFile(path,'utf8'));
run(original,n,blocks,lanes,Number(p1),Number(p2),sheets,frame,line=>console.log(line));
