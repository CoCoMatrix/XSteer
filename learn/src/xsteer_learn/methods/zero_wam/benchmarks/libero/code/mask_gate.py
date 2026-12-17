"""Verify token-pair visibility from two independently produced PPU span masks."""
import inspect
import torch

def validated_runs(plan, nq, nk):
    cursor = 0
    for start,end,spans in plan:
        if start != cursor or not start < end <= nq:
            raise ValueError(f'invalid query bounds {start}:{end} at {cursor}/{nq}')
        last = 0
        for left,right in spans:
            if not last <= left < right <= nk:
                raise ValueError(f'invalid key bounds {left}:{right} at {last}/{nk}')
            last = right
        cursor = end
    if cursor != nq:
        raise ValueError(f'mask covers {cursor} of {nq} queries')

def exact_visibility(cached, fresh, nq, nk):
    """Compare every Boolean cell; each represented query range has identical rows."""
    validated_runs(cached,nq,nk)
    validated_runs(fresh,nq,nk)
    def key_row(spans):
        row=torch.zeros(nk,dtype=torch.bool)
        for left,right in spans: row[left:right]=True
        return row
    q=i=j=0
    while q<nq:
        a,b=cached[i],fresh[j]
        av,bv=key_row(a[2]),key_row(b[2])
        if not torch.equal(av,bv):
            return q,int(torch.nonzero(av!=bv)[0].item())
        q=min(a[1],b[1])
        i+=int(a[1]==q)
        j+=int(b[1]==q)
    return None

def install_checked(module):
    from cached_visibility import install_cached
    cls=module.ICLAttentionBackend
    methods={'self_mask':'build_training_self_mask','cross_mask':'build_cross_mask'}
    original={field:getattr(cls,method).__func__ for field,method in methods.items()}
    stats=install_cached(module,validate_hits=False)
    for field, method in methods.items():
        cached=getattr(cls,method).__func__
        base=original[field]
        stat=stats[field]
        stat.update(checks=0,bits_checked=0,mismatches=0,first_mismatch=None)
        def wrap(owner,*args,_field=field,_cached=cached,_base=base,_stat=stat,**kw):
            _cached(owner,*args,**kw)
            before=_stat['hits']
            plan=_cached(owner,*args,**kw)
            assert _stat['hits']==before+1
            fresh=_base(owner,*args,**kw)
            bound=inspect.signature(_base).bind(owner,*args,**kw).arguments
            nq=len(bound['seq_ids'] if _field=='self_mask' else bound['query_seq_ids'])
            nk=nq if _field=='self_mask' else len(bound['encoder_seq_ids'])
            try: mismatch=exact_visibility(plan,fresh,nq,nk)
            except ValueError as e: mismatch=str(e)
            _stat['checks']+=1
            if mismatch is not None:
                _stat['mismatches']+=1
                if _stat['first_mismatch'] is None:_stat['first_mismatch']=dict(shape=[nq,nk],where=mismatch)
                # Gather a failure receipt across all ranks without using a known bad mask in the trial.
                selected=fresh
            else:
                _stat['bits_checked']+=nq*nk
                selected=plan
            setattr(owner,_field,selected)
            return selected
        setattr(cls,method,classmethod(wrap))
    return stats
