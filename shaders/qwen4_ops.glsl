// Qwen4's residual is four independently normalized streams.
shared float pooled_dims[128];
#include "qwen4_pool.glsl"
shared uint hist[64], above[64], equal[64], threshold, remaining;

// Keep the last four raw index keys until the pool is complete. Rotate its
// normalized mean to the first member's position and store it as FP16.
void pool_index_key() {
    uint pos=w[p.d], slot=pos%4;
    for(uint i=lane;i<128;i+=64) w[p.b+slot*128+i]=w[p.a+i];
#ifdef PROMPT
    if(p.m!=0 && token<p.n)
        for(uint i=lane;i<512;i+=64) w[p.m+i]=w[p.b+i];
#endif
    if(slot!=3) return;
    float ss=0;
    for(uint i=lane;i<128;i+=64) {
        float v=0.25*(readf(p.b+i)+readf(p.b+128+i)+readf(p.b+256+i)+readf(p.a+i));
        pooled_dims[i]=v; ss+=v*v;
    }
    write_pool(ss,pos,uvec3(w[p.j],w[p.j+1],w[p.j+2]),p.c,p.e,p.f,p.g,p.h);
}

#ifdef PROMPT
// Verification rows in parallel (op 45). Positions are consecutive, so each
// row rebuilds the four-slot ring as it stands after its own key from the
// batch's keys (row stride p.i) and the ring before the batch, which
// verification leaves unchanged; commit copies the accepted row's ring.
void pool_index_key_rows() {
    uint pos=w[p.d], slot=pos%4;
    for(uint s=0;s<4;s++) {
        uint back=(pos-s)&3u, src=back<=token ? p.a-back*p.i : p.b+s*128;
        for(uint i=lane;i<128;i+=64) w[p.m+s*128+i]=w[src+i];
    }
    if(slot!=3) return;
    float ss=0;
    for(uint i=lane;i<128;i+=64) {
        float v=0.25*(readf(p.m+i)+readf(p.m+128+i)+readf(p.m+256+i)+readf(p.a+i));
        pooled_dims[i]=v; ss+=v*v;
    }
    write_pool(ss,pos,uvec3(w[p.j],w[p.j+1],w[p.j+2]),p.c,p.e,p.f,p.g,p.h);
}
#endif

void score_pools() {
    uint n=(w[p.d]+1)/4;
    if(n<=p.e) return;
    for(uint first=row*4;first<n;first+=gl_NumWorkGroups.x*4) {
        uint block=first+lane/16, t=lane%16;
        vec4 s=vec4(0);
        if(block<n) for(uint j=t;j<64;j+=16) {
            vec2 key=unpackHalf2x16(w[p.b+block*64+j]);
            for(uint h=0;h<4;h++) {
                uint q=p.a+h*128+2*j;
                s[h]+=dot(key,vec2(readf(q),readf(q+1)));
            }
        }
        // The first lane of each 16-lane cluster consumes the same reduction
        // tree for all four heads. Keep the partial sums in wave registers.
        for(uint step=8;step!=0;step/=2) s+=subgroupShuffleDown(s,step);
        if(t==0 && block<n) {
            vec4 positive=max(s,vec4(0));
            put(p.c+block,((positive.x+positive.y)+positive.z)+positive.w);
        }
    }
}

#ifndef PROMPT
// Coarse, monotonic bins for nonnegative finite scores. Saturating the end
// bins changes their population only; the final cutoff uses all float bits.
uint score_bin(uint bits) {
    return uint(clamp(int(bits>>20)-111*8,0,255));
}
shared uint buckets[256], boundary[1024], bucket_size, cutoff_bin;

void count_pool_bins() {
    uint n=(w[p.c]+1)/4, first=row*512;
    if(n<=p.d || first>=n) return;
    for(uint b=lane;b<256;b+=64) buckets[b]=0;
    barrier();
    for(uint i=first+lane;i<min(first+512,n);i+=64)
        atomicAdd(buckets[score_bin(w[p.a+i])],1);
    barrier();
    for(uint b=lane;b<256;b+=64) w[p.b+row*256+b]=buckets[b];
}

#endif

// Radix-select the kth nonnegative score. Emit all scores above the cutoff,
// then as many ties as needed in cache order, followed by the live tail.
void select_pools() {
    uint len=w[p.d]+1,n=len/4,keep=p.e;
    if(lane==0) w[p.c]=4*min(n,keep)+len%4-1;
    if(n<=keep) {
        for(uint i=lane;i<=n;i+=64) w[p.b+i]=i;
        return;
    }
#ifndef PROMPT
    // Independent workgroups counted 512-score tiles. Only scores in the
    // bucket containing rank K need refinement. A crowded bin uses the
    // unrestricted radix path, including when every score is the same.
    uint tiles=(n+511)/512;
    for(uint b=lane;b<256;b+=64) {
        uint count=0;
        for(uint i=0;i<tiles;i++) count+=w[p.f+i*256+b];
        buckets[b]=count;
    }
    barrier();
    if(lane==0) {
        uint k=keep;
        for(int b=255;b>=0;b--) {
            if(k<=buckets[b]) {
                cutoff_bin=b; bucket_size=buckets[b]; remaining=k;
                break;
            }
            k-=buckets[b];
        }
        threshold=0; hist[0]=0;
        if(bucket_size>1024) remaining=keep;
    }
    barrier();
    bool compact=bucket_size<=1024;
    if(compact) {
        for(uint i=lane;i<n;i+=64) {
            uint s=w[p.a+i];
            if(score_bin(s)==cutoff_bin) boundary[atomicAdd(hist[0],1)]=s;
        }
    }
#else
    if(lane==0) { threshold=0; remaining=keep; }
#endif
    barrier();
    uint mask=0;
    for(int shift=30;shift>=0;shift-=6) {
        hist[lane]=0; barrier();
#ifndef PROMPT
        for(uint i=lane;i<(compact ? bucket_size : n);i+=64) {
            uint s=compact ? boundary[i] : w[p.a+i];
#else
        for(uint i=lane;i<n;i+=64) {
            uint s=w[p.a+i];
#endif
            if((s&mask)==threshold) atomicAdd(hist[(s>>shift)&63],1);
        }
        barrier();
        if(lane==0) for(int b=63;b>=0;b--) {
            if(remaining<=hist[b]) { threshold|=uint(b)<<shift; break; }
            remaining-=hist[b];
        }
        mask|=63u<<shift;
        barrier();
    }
#ifndef PROMPT
    if(lane==0) { w[p.g]=threshold; w[p.b+keep]=n; }
#else
    uint start=lane*n/64,end=(lane+1)*n/64,ng=0,ne=0;
    for(uint i=start;i<end;i++) {
        uint s=w[p.a+i]; ng+=uint(s>threshold); ne+=uint(s==threshold);
    }
    above[lane]=ng; equal[lane]=ne; barrier();
    if(lane==0) {
        uint a=0,b=0;
        for(uint i=0;i<64;i++) {
            uint g=above[i],e=equal[i];
            above[i]=a; equal[i]=b; a+=g; b+=e;
        }
        for(uint i=0;i<64;i++) equal[i]+=a;
        w[p.b+keep]=n;
    }
    barrier();
    ng=above[lane]; ne=equal[lane];
    for(uint i=start;i<end;i++) {
        uint s=w[p.a+i];
        if(s>threshold) w[p.b+ng++]=i;
        else if(s==threshold && ne<keep) w[p.b+ne++]=i;
    }
#endif
}

#ifndef PROMPT
// Rank four consecutive pools per lane. Separate workgroups handle 256 pools
// each so the final scatter can preserve source order across the whole cache.
void scatter_pools() {
    uint n=(w[p.d]+1)/4;
    if(n<=p.e || row*256>=n) return;
    uint cutoff=w[p.c], start=row*256+4*lane;
    uint larger=0,ties=0;
    for(uint i=start;i<min(start+4,n);i++) {
        uint s=w[p.a+i];
        larger+=uint(s>cutoff); ties+=uint(s==cutoff);
    }
    if(p.op==39) {
        float g=sum64(float(larger)), e=sum64(float(ties));
        if(lane==0) { w[p.c+1+2*row]=uint(g); w[p.c+2+2*row]=uint(e); }
        return;
    }
    uint prior=0, prior_ties=0, total=0;
    for(uint i=lane;i<(n+255)/256;i+=64) {
        uint g=w[p.c+1+2*i];
        total+=g;
        if(i<row) { prior+=g; prior_ties+=w[p.c+2+2*i]; }
    }
    prior=uint(sum64(float(prior)));
    prior_ties=uint(sum64(float(prior_ties)))+uint(sum64(float(total)));
    prior+=subgroupExclusiveAdd(larger); prior_ties+=subgroupExclusiveAdd(ties);
    uint g=subgroupAdd(larger), e=subgroupAdd(ties);
    if(lane==0) { hist[0]=g; hist[1]=e; }
    barrier();
    if(lane>=gl_SubgroupSize) { prior+=hist[0]; prior_ties+=hist[1]; }
    for(uint i=start;i<min(start+4,n);i++) {
        uint s=w[p.a+i];
        if(s>cutoff) w[p.b+prior++]=i;
        else if(s==cutoff && prior_ties<p.e) w[p.b+prior_ties++]=i;
    }
}
#endif

shared float sort_value[256];
shared uint sort_id[256];
void top_candidates() {
    for(uint i=lane;i<256;i+=64) {
        uint n=row*256+i;
        sort_value[i]=n>=p.c ? -1.0/0.0 : readf(p.a+(p.e==0 ? n : 2*n+1));
        sort_id[i]=n>=p.c ? 0xffffffffu : p.e==0 ? n : w[p.a+2*n];
    }
    barrier();
    for(uint k=2;k<=256;k*=2) for(uint j=k/2;j>0;j/=2) {
        for(uint pair=lane;pair<128;pair+=64) {
            uint i=(pair/j)*2*j+pair%j, other=i+j;
            float a=sort_value[i],b=sort_value[other];
            uint ia=sort_id[i],ib=sort_id[other];
            bool after=a<b || (a==b && ia>ib);
            if(after==((i&k)==0)) {
                sort_value[i]=b; sort_value[other]=a;
                sort_id[i]=ib; sort_id[other]=ia;
            }
        }
        barrier();
    }
    if(lane<p.d) {
        uint dest=p.b+2*(row*p.d+lane);
        w[dest]=sort_id[lane]; put(dest+1,sort_value[lane]);
    }
}

// The 256 router logits fit in four registers per lane. Removing a winner
// only touches its owning lane. Preserve lowest-ID ties and slot-order weights.
void route_qwen4() {
    vec4 logits;
    for(uint j=0;j<4;j++) logits[j]=readf(p.a+64*j+lane);
    float peak=0, weight=0;
    for(uint slot=0;slot<8;slot++) {
        float best=subgroupMax(max(max(logits.x,logits.y),max(logits.z,logits.w)));
        uint id=0xffffffffu;
        for(uint j=0;j<4;j++) if(logits[j]==best) id=min(id,64*j+lane);
        id=subgroupMin(id);
        if(gl_SubgroupSize==32) {
            if(gl_SubgroupInvocationID==0) {
                candidates[gl_SubgroupID]=best;
                expert_ids[gl_SubgroupID]=id;
            }
            barrier();
            bool left=candidates[0]>candidates[1] ||
                (candidates[0]==candidates[1] && expert_ids[0]<expert_ids[1]);
            best=candidates[left ? 0 : 1];
            id=expert_ids[left ? 0 : 1];
            barrier();
        }
        if(slot==0) peak=best;
        if(lane==slot) { w[p.b+slot]=id; weight=exp(best-peak); }
        if(lane==id%64) logits[id/64]=-1.0/0.0;
    }
    float total=sum64(weight);
    if(lane<8) put(p.c+lane,weight/total);
}

// Permute token/slot jobs by expert once, before the gate/up and down
// projections. Every job writes its original output row.
void order_experts() {
    for(uint i=lane;i<256;i+=64) sort_id[i]=0;
    if(p.d>1) for(uint i=lane;i<p.e;i+=64) w[p.b+i]=0xffffffffu;
    memoryBarrierBuffer();
    barrier();
    for(uint job=lane;job<p.c;job+=64)
        atomicAdd(sort_id[w[p.a+job]],1);
    barrier();
    if(lane==0) {
        uint offset=0;
        for(uint i=0;i<256;i++) {
            uint count=sort_id[i]; sort_id[i]=offset; offset+=(count+p.d-1)/p.d*p.d;
        }
    }
    barrier();
    for(uint job=lane;job<p.c;job+=64) {
        uint dest=atomicAdd(sort_id[w[p.a+job]],1);
        w[p.b+dest]=job;
    }
}
// Emit a descriptor per nonempty segment and one original job ID per route.
void segment_experts() {
    for(uint i=lane;i<256;i+=64) sort_id[i]=0;
    for(uint i=lane;i<p.e;i+=64) w[p.b+i]=0;
    memoryBarrierBuffer();
    barrier();
    for(uint job=lane;job<p.c;job+=64) atomicAdd(sort_id[w[p.a+job]],1);
    barrier();
    if(lane==0) {
        uint offset=0,tile=0;
        for(uint id=0;id<256;id++) {
            uint count=sort_id[id];
            sort_id[id]=offset;
            for(uint j=0;j<count;j+=p.d)
                w[p.b+tile++]=(offset+j)|(min(count-j,p.d)<<24);
            offset+=count;
        }
    }
    barrier();
    for(uint job=lane;job<p.c;job+=64) {
        uint dest=atomicAdd(sort_id[w[p.a+job]],1);
        w[p.b+p.e+dest]=job;
    }
}
#define KV_WRITABLE
#include "qwen4_kv.glsl"
// One workgroup quantizes both blocks of a pair, so each scale word has one writer.
void cache_write_pair() {
#ifdef PROMPT
    if(token>0 && w[p.c]==w[p.c-1]) return;
#endif
    uint source=p.a+row*64, pair=row%4;
    uint head=p.b+(w[p.c]*(p.d/8)+row/4)*Q8_HEAD_WORDS;
    scratch[lane]=abs(readf(source+lane));
    barrier();
    for(uint s=16;s>0;s/=2) {
        if(lane%32<s) scratch[lane]=max(scratch[lane],scratch[lane+s]);
        barrier();
    }
    vec2 scales=vec2(scratch[0],scratch[32])/127.0;
    if(lane==0) {
        kv_words[head+Q8_SCALE_OFFSET+pair]=packHalf2x16(scales);
#ifdef PROMPT
        kv_stage[head+Q8_SCALE_OFFSET+pair]=packHalf2x16(scales);
#endif
    }
    if(lane<16) {
        float scale=scales[lane/8];
        uint bits=0;
        for(uint i=0;i<4;i++) {
            float x=readf(source+lane*4+i);
            bits|=(uint(int(roundEven(scale==0 ? 0 : x/scale)))&255u)<<(8*i);
        }
        kv_words[head+pair*16+lane]=bits;
#ifdef PROMPT
        kv_stage[head+pair*16+lane]=bits;
#endif
    }
}
void qwen4_op() {
    if(p.op==43) {
        if(w[p.d]!=0) return;
        // One workgroup per language projects the float input to the LM head.
        float dot_product=0.0;
        for(uint i=lane;i<2048;i+=64)
            dot_product+=readf(p.a+i)*readf(p.b+row*2048+i);
        float score=sum64(dot_product);
        if(lane==0) put(p.c+row,score+readf(p.b+30*2048+row));
        return;
    }
    if(p.op==44) {
        if(w[p.d]!=0) {
            // This row may still hold an answer bias from the previous block.
            if(lane<18) put(p.c+lane,0.0);
            return;
        }
        // One workgroup per output position. The 18 unique rows of A share
        // a softmax and the maximum probability used by the confidence gate.
        if(lane<30) scratch[lane]=readf(p.a+lane);
        barrier();
        float peak=scratch[0];
        for(uint i=1;i<30;i++) peak=max(peak,scratch[i]);
        float prob=lane<30 ? exp(scratch[lane]-peak) : 0.0;
        barrier();
        float total=sum64(prob);
        if(lane<30) scratch[lane]=prob/total;
        barrier();
        if(lane<18) {
            uint gate=p.b+18*30;
            float pm=scratch[0];
            for(uint i=1;i<30;i++) pm=max(pm,scratch[i]);
            float g=clamp((pm-readf(gate+1))/(readf(gate+2)-readf(gate+1)),0.0,1.0);
            float threshold=min(pm,readf(gate+3));
            float full=0.0, agreed=-1.0/0.0, largest=-1.0/0.0;
            for(uint i=0;i<30;i++) {
                float a=readf(p.b+lane*30+i);
                full+=scratch[i]*a;
                largest=max(largest,a);
                if(scratch[i]>=threshold) agreed=max(agreed,a);
            }
            put(p.c+lane,readf(gate)*mix(largest>=0.0 ? agreed : 0.0,full,g));
        }
        return;
    }
    if(p.op==42) {
        // Each recent token occurs in exactly one lane. Apply penalties before
        // the full-vocabulary argmax or top-k reduction.
        uint id=w[p.b+lane];
        if(id!=0xffffffffu) {
            float v=readf(p.a+id), repeat=uintBitsToFloat(p.d);
            put(p.a+id,(v<0.0 ? v*repeat : v/repeat)-uintBitsToFloat(p.c));
        }
        return;
    }
    if(p.op==41) { cache_write_pair(); return; }
    if(p.op==38) { segment_experts(); return; }
#ifndef PROMPT
    if(p.op==39 || p.op==40) { scatter_pools(); return; }
#endif
    if(p.op==37) { order_experts(); return; }
    if(p.op==36) {
        float ss=0;
        for(uint i=lane;i<p.c;i+=64) {
            float x=readf(p.a+row*p.c+i);
            ss+=x*x;
        }
        float inv=inversesqrt(sum64(ss)/float(p.c)+uintBitsToFloat(p.d));
        if(lane==0) put(p.b+row,inv);
        return;
    }
#ifndef PROMPT
    if(p.op==35) { count_pool_bins(); return; }
#endif
    if(p.op==34) { delta(); return; }
    if(p.op==33) {
        uint q=p.a+(row%p.k)*128, k=q+p.k*128;
        float qs=0, ks=0;
        for(uint t=lane;t<128;t+=64) {
            float x=readf(q+t), y=readf(k+t);
            qs+=x*x; ks+=y*y;
        }
        float qscale=inversesqrt(sum64(qs)+uintBitsToFloat(p.l))*inversesqrt(128.0);
        float kscale=inversesqrt(sum64(ks)+uintBitsToFloat(p.l));
        if(lane==0) {
            float a=readf(p.b+row)+readf(p.d+row);
            put(p.g+4*row,qscale);
            put(p.g+4*row+1,kscale);
            put(p.g+4*row+2,exp(readf(p.e+row)*(max(a,0.0)+log(1.0+exp(-abs(a))))));
            put(p.g+4*row+3,sigmoid(readf(p.c+row)));
        }
        return;
    }
    if(p.op==32) { top_candidates(); return; }
    if(p.op==29) { pool_index_key(); return; }
#ifdef PROMPT
    if(p.op==45) { pool_index_key_rows(); return; }
#endif
    if(p.op==30) { score_pools(); return; }
    if(p.op==31) { select_pools(); return; }
    if(p.op==21 && idx<p.d) {
        put(p.c+idx,silu(readf(p.a+idx)/float(p.e)));
    } else if(p.op==22 && idx<p.d) {
        float v=0;
        for(uint h=0;h<p.e;h++)
            v+=readf(p.a+h*p.d+idx)*sigmoid(readf(p.b+h*p.d+idx));
        put(p.c+idx,v/float(p.e));
    } else if(p.op==23 && idx<p.e*p.f) {
        float gate=2*sigmoid(readf(p.c+idx/p.e)/float(p.f));
        put(p.d+idx,readf(p.a+idx)+gate*readf(p.b+idx%p.e));
    } else if(p.op==24 && idx<p.d) {
        put(p.c+idx,sigmoid(readf(p.a+idx))*readf(p.b+idx));
    } else if(p.op==25) {
        float s=0;
        for(uint c=lane;c<p.d;c+=64) s+=readf(p.a+row*p.d+c)*readf(p.b+c);
        s=sum64(s);
        if(lane==0) put(p.c+row,s);
    } else if(p.op==26 && idx<p.e) {
        float v=0;
        for(uint i=0;i<p.f;i++) v+=readf(p.a+i*p.e+idx)*readf(p.b+i);
        put(p.d+idx,v+sigmoid(readf(p.g))*readf(p.c+idx));
    } else if(p.op==27) {
        float s=0;
        for(uint c=lane;c<p.e;c+=64) s+=readf(p.a+row*p.e+c)*readf(p.b+row*p.e+c);
        s=sum64(s)*inversesqrt(float(p.e));
        float gate=sigmoid(sign(s)*sqrt(max(abs(s),1e-6)));
        for(uint c=lane;c<p.e;c+=64) put(p.d+row*p.e+c,gate*readf(p.c+c));
    } else if(p.op==28 && idx<p.g) {
        uint hist=p.e+idx*9;
        vec2 w0=unpackHalf2x16(w[p.d+2*idx]), w1=unpackHalf2x16(w[p.d+2*idx+1]);
        float cur=readf(p.c+idx);
        float conv=dot(w0,vec2(readf(hist),readf(hist+3)))+dot(w1,vec2(readf(hist+6),cur));
        for(uint i=0;i<8;i++) w[hist+i]=w[hist+i+1];
        put(hist+8,cur);
#ifdef PROMPT
        if(p.m!=0 && token<p.n)
            for(uint i=0;i<9;i++) w[p.m+idx*9+i]=w[hist+i];
#endif
        put(p.f+idx,readf(p.a+idx)+(readf(p.b+idx)+silu(conv)));
    }
}
