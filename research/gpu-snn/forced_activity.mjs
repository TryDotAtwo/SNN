// SPDX-License-Identifier: Apache-2.0
// Sufficient reset-and-fire invariants for the untrained synthetic family.
// Method, units and domain: forced-activity.md. No trajectories are simulated.
function check(ok, why) { if (!ok) throw Error(why); }
function natural(s,zero=false){
    const x=Number(s);
    check(Number.isSafeInteger(x) && x>=(zero?0:1),"expected a natural number");
    return x;
}

// Each row specifies a candidate cell, integer bias and signed inputs.
// The supplied candidates must pass the shared initial step with all bits
// zero. An unknown bit can always be zero for the purpose of a lower bound.
// For nonnegative and inhibitory terms alike retain the actual multiplicity.
function invariant(rows,threshold){
    const alive=new Set();
    check(new Set(rows.map(r=>r.id)).size===rows.length,"duplicate candidate");
    for(const {id,bias} of rows) {
        if(bias>=threshold)alive.add(id);
    }
    const initial=alive.size;
    function floor(row,ones){
        let x=row.bias;
        for(const [src,w] of row.terms)if(w<0 || ones.has(src))x+=w;
        return x;
    }
    const empty=new Set(), direct=new Set();
    for(const row of rows)if(alive.has(row.id) && floor(row,empty)>=threshold)direct.add(row.id);
    for(;;){
        let removed=0;
        for(const row of rows)if(alive.has(row.id) && floor(row,alive)<threshold){
            alive.delete(row.id);
            ++removed;
        }
        if(!removed)break;
    }
    for(const id of direct)check(alive.has(id),"inconsistent bounds");
    return {initial,direct,alive};
}

// Exact transcription of the original generator, uint32 arithmetic.
// Weights are stored in units of 1/64. Only potentially always-firing
// neurons need rows. Other biases are at most 28 and fail at the first step.
function mix(x){
    x^=x>>>16; x=Math.imul(x,0x7feb352d);
    x^=x>>>15; x=Math.imul(x,0x846ca68b);
    return (x^x>>>16)>>>0;
}
function weight(x){
    const h=mix(x);
    return (h>>>31?-1:1)*(1+(h&7));
}
function device(row,col){
    return 32*(2*Math.floor(row/8)+(col%2))+4*(row%8)+Math.floor(col/2);
}
function candidateRows(shape,seed,warp,regions){
    const {tiles,groups,inputs,ports}=shape;
    const nt=tiles/regions, pairs=Math.floor(groups/2/regions);
    const tensor=128*tiles;
    check(Number.isInteger(nt)&&nt>0&&pairs>0&&groups%2===0,"bad local grouping");
    const x=(seed+warp)>>>0,salt=mix(x),rows=[],send=[];
    const cuda=Array.from({length:groups},(_,g)=>mix(x^mix(0xb3ab27d9+g)));
    for(let r=0;r<regions;r++){
        const base=128*nt*r, first=2*pairs*r;
        const end=r+1===regions?groups:first+2*pairs;
        const nc=32*(end-first);
        check(nc<=nt*128 && ports<=32,"invalid local layout");
        send.push(Array.from({length:ports},(_,l)=>tensor+32*first+l));
        for(let g=first;g<end;g++){
            const lane=cuda[g]&31;
            const local=32*(g-first)+lane, terms=[];
            for(let e=0;e<inputs;e++){
                const src=base+((local+128*e)%(128*nt));
                terms.push([src,weight((cuda[g]^0x7256b4c3)+32*e+lane)]);
            }
            rows.push({id:tensor+32*g+lane,bias:72,terms});
        }
        for(let j=0;j<nt;j++){
            const t=r*nt+j, p=mix(salt^(0xa73fc09b+t))%128;
            const slot=Math.floor(p/32),lane=p%32;
            const row=8*Math.floor(slot/2)+Math.floor(lane/4);
            const col=2*(lane%4)+slot%2;
            check(device(row,col)===p,"fragment coordinates");
            // Parameter addressing uses the generator's whole-warp tile
            // sequence. Spike addressing wraps at the end of the region.
            const key=mix(salt^mix(t*32+(t+1)%tiles));
            const src=base+128*((j+1)%nt),terms=[];
            for(let k=0;k<16;k++){
                const u=src+device(8*Math.floor(k/8)+col,k%8);
                terms.push([u,weight(key+16*row+k)]);
            }
            const local=128*j+p;
            if(local<nc){
                const g=first+Math.floor(local/32);
                terms.push([tensor+32*first+local,weight((cuda[g]^0x3004bacd)+(local%32))]);
            }
            rows.push({id:128*t+p,bias:72,terms});
        }
    }
    return {rows,send,tensor};
}

function archiveShape(g,m){
    function field(s,name){
        const a=s.match(new RegExp(" "+name+" = ([0-9]+);"));
        check(a,"missing archive field "+name);
        return Number(a[1]);
    }
    const shape={n:field(g,"roi_count"),groups:field(g,"cuda_groups_per_warp"),
        tiles:field(g,"tensor_tiles_per_warp"),ports:field(m,"matched_portal_lanes"),
        inputs:field(m,"matched_cuda_inputs")};
    check(field(g,"tensor_tile_cells")===128&&field(g,"cuda_group_cells")===32&&
          shape.inputs===2&&field(m,"matched_tensor_fanin")===16&&
          field(m,"matched_local_portal_clique")===0,"different recurrence");
    return shape;
}
function archiveLayout(g,m,n,blocks,width){
    const b=g.match(/desktop_layout = compute_block_count == ([0-9]+);/);
    check(b&&blocks===Number(b[1]),"specify explicit groups for a non-desktop layout");
    const begin=m.indexOf("inline void repack_desktop(");
    const key=" w"+width+"{{";
    const p=m.indexOf(key,begin),q=m.indexOf("}};",p);
    check(begin>=0&&p>=0&&q>p,"missing archived ownership");
    const table=new Map([...m.slice(p,q).matchAll(/\{\s*(\d+),\s*"([123]+)"\}/g)]
        .map(a=>[Number(a[1]),a[2]]));
    check(table.size>0,"missing recipes");
    const count=[];
    for(let i=0;i<blocks;i++){
        const stop=Math.floor((i+1)*n/blocks);
        const excess=stop-Math.floor(i*n/blocks)-2*width;
        const recipe=table.get(i);
        check(!recipe||recipe.length===width,"layout width");
        for(let j=0;j<width;j++)count.push(recipe?Number(recipe[j]):2+Number(j<excess)-Number(j< -excess));
        check(count.reduce((a,b)=>a+b,0)===stop,"layout region count");
    }
    return count;
}
function outDegree(n,arcs){
    const degree=Array(n).fill(0);
    for(const [src,dst] of arcs){
        check(Number.isSafeInteger(src)&&Number.isSafeInteger(dst)&&
              src>=0&&src<n&&dst>=0&&dst<n,"edge labels");
        ++degree[src];
    }
    return degree;
}
function readArcs(src){
    const rows=src.trim().split(/\r?\n/), keys=rows.shift().split(',');
    const u=keys.indexOf("src"),v=keys.indexOf("dst");
    check(u>=0&&v>=0,"expected src,dst columns");
    return rows.map(row=>{
        const a=row.split(',');
        check(a.length===keys.length&&/^\d+$/.test(a[u])&&/^\d+$/.test(a[v]),"arc record");
        return [Number(a[u]),Number(a[v])];
    });
}

function certificate(shape,layout,seed,layers,degree){
    const {tiles,groups,n,ports}=shape;
    check(seed>=0&&Number.isSafeInteger(seed)&&seed<=0xffffffff,"seed");
    check(layout.every(r=>Number.isInteger(r)&&1<=r&&r<=3)
        && layout.reduce((a,b)=>a+b,0)===n,"explicit group sizes");
    const warps=layers*layout.length,cells=warps*(128*tiles+32*groups);
    check(Number.isSafeInteger(cells)&&cells>0&&cells<=0x7fffffff,"signed cell offsets");
    let sinks=0,first=0,cc=0,tt=0,dc=0,dt=0,total=0,ones=0,mass=0;
    const marks=[];
    for(let w=0;w<warps;w++){
        const {rows,send,tensor}=candidateRows(shape,seed,w,layout[w%layout.length]);
        const {initial,direct,alive}=invariant(rows,64);
        const high=new Set(rows.filter(r=>r.bias>=64).map(r=>r.id));
        first+=initial;
        // All surviving Tensor cells remain mutually reachable within the
        // region. A non-portal CUDA cell whose return neuron was removed
        // has no remaining outgoing local or regional edge.
        const portals=new Set(send.flat());
        for(const {id,terms} of rows)if(id<tensor && alive.has(id)){
            for(const [src] of terms)if(src>=tensor && !alive.has(src) && !portals.has(src))sinks++;
        }
        for(const i of direct)if(i<tensor)dt++;else dc++;
        for(const i of alive)if(i<tensor)tt++;else cc++;
        for(const port of send){
            ones+=port.filter(i=>high.has(i)).length;
            const a=port.filter(i=>alive.has(i)).length;
            check(a<=1,"one high bias per group required for this output format");
            if(a){
                if(degree)mass+=degree[total%n];
                marks.push(total);
            }
            total++;
        }
    }
    check(total===n*layers,"region count");
    const responsive=cells-cc-tt;
    // Conditional on a strongly connected region graph (not assumed for
    // arbitrary inputs), every surviving Tensor cell is linked and only
    // the counted CUDA sinks fall outside its component. See the proof.
    const conditionalScc=(ports>=3 && n*layers>1)?responsive-sinks:"-";
    const alphabet=(BigInt(ports)**BigInt(marks.length))*(BigInt(ports+1)**BigInt(total-marks.length));
    const bits=alphabet===1n?0:(alphabet-1n).toString(2).length;
    check(Number.isSafeInteger(mass),"degree total outside exact integer range");
    return {summary:[seed,layers,cells,first,dc,dt,cc,tt,responsive,total,ones,
                     marks.length,degree?mass:"-",bits,sinks,conditionalScc],marks};
}

// Optional arcs describe the base graph. Only out-degrees are used and
// they must be preserved on each layer, as with the cyclic covers.
// Region r corresponds to bit r%4 of digit floor(r/4), left to right.
function packHex(indices,n){
    const words=new Uint8Array(Math.ceil(n/4));
    for(const id of indices)words[Math.floor(id/4)]|=1<<(id%4);
    return Array.from(words,x=>x.toString(16)).join('');
}

function report(g,m,shapeArgs,groupText,arcText,seedList,sheetList,write){
    const shape=archiveShape(g,m);
    const layout=groupText===null?archiveLayout(g,m,shape.n,...shapeArgs):
        groupText.trim().split(/\s+/).map(x=>natural(x));
    const d=arcText===null?null:outDegree(shape.n,readArcs(arcText));
    write("seed,sheets,cells,first_spikes,direct_cuda,direct_tensor,fixed_cuda,fixed_tensor,variable_upper,regions,first_nonempty,fixed_portals,fixed_per_frame,alphabet_bits_upper,return_sinks,scc_if_strong,portal_hex");
    for(const s of seedList)for(const k of sheetList){
        const {summary,marks}=certificate(shape,layout,natural(s,true),natural(k),d);
        write([...summary,packHex(marks,k*shape.n)].join(','));
    }
}

// node forced_activity.mjs BLOCKS WIDTH SEEDS SHEETS [base.csv]
// node forced_activity.mjs --groups layout.txt SEEDS SHEETS [base.csv]
// SEEDS and SHEETS are comma-separated. Only the archived synthetic
// dynamics and generator are supported. Run from this checkout.
import { readFile } from 'node:fs/promises';
const [first,second,seeds,sheets,csv,...more]=process.argv.slice(2);
check(seeds&&sheets&&!more.length,"need layout, seeds, sheets and optional arcs");
const source=p=>readFile(new URL('../../'+p,import.meta.url),'utf8');
const explicit=first==='--groups';
check(/^\d+(,\d+)*$/.test(seeds)&&/^\d+(,\d+)*$/.test(sheets),"numerical lists");
report(await source("region_graph.hpp"),await source("region_matched.hpp"),
       explicit?[]:[natural(first),natural(second)],
       explicit?await readFile(second,"utf8"):null,
       csv?await readFile(csv,"utf8"):null,
       seeds.split(','),sheets.split(','),line=>console.log(line));
