"""Run offline with python -B test_stories.py."""
import hashlib
from pathlib import Path
import numpy as np
from stories import Story

def run():
    base=Path(__file__).resolve().parent
    for name,oid in [('stories260K.bin','cfebf5a594edee35c18c88b12ef45de3b6d9aaa9'),
                     ('tok512.bin','be175e5ee3902928bcbaa538d4a62e462fe56414')]:
        data=(base/name).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==oid
    s=Story()
    assert s.n_parameters==260032
    assert s.encode("Once upon a time")==[1,403,407,261,378]
    for text in ["","Once upon a time","  A child named Tim.\n","ёжик 🦔","U.S. $42.11 ñ"]:
        assert s.decode(s.encode(text))==text
    ids=np.array([s.encode("Once upon a time"),[1,403,407,261,259]])
    logits,states=s.forward(ids)
    assert logits.shape==(2,5,512) and logits.dtype==np.float64 and len(states)==6
    assert all(v.shape==(2,5,64) and v.dtype==np.float64 for v in states)
    np.testing.assert_array_equal(states[0],s.emb[ids])
    np.testing.assert_allclose(logits[0,:4],logits[1,:4],atol=1.e-12)
    np.testing.assert_allclose(logits[0],s.forward(ids[:1])[0][0],atol=1.e-12)
    for layer in range(6):
        dz=np.zeros_like(states[layer])
        np.testing.assert_allclose(s.forward(ids,inject=(layer,dz))[0],logits)
        dz[0,2,7]=1.e-3
        zz,ss=s.forward(ids,inject=(layer,dz))
        np.testing.assert_array_equal(ss[layer],states[layer]+dz)
        np.testing.assert_allclose(zz[1],logits[1],atol=1.e-12)
        np.testing.assert_allclose(zz[0,:2],logits[0,:2],atol=1.e-12)
        assert np.linalg.norm(zz[0,2]-logits[0,2])>1.e-6
        if layer==5:np.testing.assert_allclose(zz[0,3:],logits[0,3:],atol=1.e-12)
    # SHA-256 of expected_stdout in karpathy/llama2.c test_all.py at 350e04fe.
    text=s.greedy(steps=200)
    assert hashlib.sha256(text.encode()).hexdigest()=='beeb5cb46785efee81a8545300b31e396b595e5ce6f3b77db201545501981d14'
    print('PASS: Git SHA, tokenizer round trip, float64, batching, all 6 injection sites, causality and 200-token reference.')

if __name__=='__main__':run()
