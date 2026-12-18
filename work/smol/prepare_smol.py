"""Local float64 SmolLM2-135M forward pass with NumPy. No network or pickle.
Inputs: model.safetensors, tokenizer.json, and ../lm_data/stories_validation.jsonl.
The official HF config is embedded. A local config.json, if supplied, is checked.
"""
import os
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '2')

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import time
import unicodedata
import numpy as np

ROOT = Path(__file__).resolve().parent
TEXT = ROOT.parent / 'lm_data' / 'stories_validation.jsonl'
CONFIG = dict(model_type='llama', hidden_size=576, intermediate_size=1536,
              num_hidden_layers=30, num_attention_heads=9, num_key_value_heads=3,
              vocab_size=49152, tie_word_embeddings=True, rope_theta=100000,
              rope_interleaved=False, rope_scaling=None, rms_norm_eps=1e-5,
              hidden_act='silu', attention_bias=False, max_position_embeddings=8192)
MODEL_SHA = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
TEXT_SHA = '5213e1040428f2043ec704e6e4e3eb3bac69ee67e04774a9db20e8d9b2ef573b'
TOKENIZER_BLOB = 'f922b1797f0c88e71addc8393787831f2477a4bd'
NCTX = 24


def require(ok, *message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def asset(name):
    for path in (ROOT / name, ROOT / ('smol_' + name),
                 ROOT.parent / 'lm15' / ('smol_' + name)):
        if path.is_file():
            return path
    raise FileNotFoundError(ROOT / name)


def git_blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()


class Tokenizer:
    """Digits, then ByteLevel GPT-2 splitting, then BPE. No inserted BOS."""
    def __init__(self, path):
        raw = path.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        self.blob = git_blob(raw)
        if self.blob != TOKENIZER_BLOB:
            # A browser's Save As may only have changed newlines or the BOM.
            raw = raw.removeprefix(b'\xef\xbb\xbf').replace(b'\r\n', b'\n')
            raw = next((v for v in (raw, raw.rstrip(b'\n'), raw.rstrip(b'\n') + b'\n')
                        if git_blob(v) == TOKENIZER_BLOB), raw)
        require(git_blob(raw) == TOKENIZER_BLOB, 'Unexpected tokenizer Git object', self.blob)
        obj = json.loads(raw)
        require(obj['normalizer'] is None and obj['post_processor'] is None,
                'Unexpected normalization or postprocessing')
        seq = obj['pre_tokenizer']['pretokenizers']
        require(len(seq) == 2 and seq[0] == {'type':'Digits', 'individual_digits':True}
                and seq[1]['type'] == 'ByteLevel' and not seq[1]['add_prefix_space']
                and seq[1]['use_regex'], 'Unsupported pretokenizer')
        model = obj['model']
        require(model['type'] == 'BPE' and not model.get('ignore_merges')
                and not model.get('byte_fallback') and not model.get('dropout'),
                'Unsupported BPE options')
        self.special = [t['content'] for t in obj['added_tokens']]
        self.vocab = model['vocab']
        self.sym = {i:x for x,i in self.vocab.items()}
        require(len(self.vocab) == CONFIG['vocab_size'] and set(self.sym) == set(range(49152)),
                'Bad vocabulary')
        self.rank = {tuple(p.split(' ') if isinstance(p,str) else p):j
                     for j,p in enumerate(model['merges'])}
        require(len(self.rank) == len(model['merges']) and
                all(x+y in self.vocab for x,y in self.rank), 'Invalid BPE merges')
        direct = {*range(33,127), *range(161,173), *range(174,256)}
        self.forward = {i:chr(i) for i in direct}
        self.forward.update({i:chr(256+j) for j,i in enumerate(sorted(set(range(256))-direct))})
        self.reverse = {v:k for k,v in self.forward.items()}
        self.cache = {}

    @staticmethod
    def chunks(text):
        # Spell out the Unicode letter/number classes on this exact alphabet.
        letters = ''.join(sorted(x for x in set(text) if unicodedata.category(x)[0] == 'L'))
        digits = ''.join(sorted(x for x in set(text) if unicodedata.category(x)[0] == 'N'))
        L, N = re.escape(letters or 'A'), re.escape(digits or '0')
        patt = rf"'s|'t|'re|'ve|'m|'ll|'d| ?[{L}]+| ?[{N}]+| ?[^\s{L}{N}]+|\s+(?!\S)|\s+"
        blocks = re.split(rf'([{N}])', text) if digits else [text]
        pieces = [w for block in blocks for w in re.findall(patt, block)]
        require(''.join(pieces) == text, 'ByteLevel split')
        return pieces

    def ids(self, piece):
        if piece in self.cache:
            return self.cache[piece]
        initial = [self.forward[i] for i in piece.encode('utf-8')]
        # Merge the lowest-rank leftmost pair in this pretoken.
        a = initial.copy()
        while len(a) > 1:
            rank,i = min((self.rank.get(pair, np.inf), i)
                         for i,pair in enumerate(zip(a,a[1:])))
            if rank == np.inf:
                break
            a[i:i+2] = [a[i]+a[i+1]]
        # Cross-check using simultaneous merges of all copies of the chosen pair.
        b = initial.copy()
        while len(b) > 1:
            valid = [p for p in zip(b,b[1:]) if p in self.rank]
            if not valid:
                break
            pair = min(valid, key=self.rank.get)
            i = 0
            c = []
            while i < len(b):
                if tuple(b[i:i+2]) == pair:
                    c.append(''.join(pair))
                    i += 2
                else:
                    c.append(b[i])
                    i += 1
            b = c
        require(a == b, 'BPE mismatch', piece)
        self.cache[piece] = [self.vocab[t] for t in a]
        return self.cache[piece]

    def encode(self, text):
        require(not any(t in text for t in self.special), 'Special token in source text')
        ids = [i for piece in self.chunks(text) for i in self.ids(piece)]
        require(self.decode(ids) == text, 'Tokenizer round-trip')
        return ids

    def decode(self, ids):
        return bytes(self.reverse[c] for i in ids for c in self.sym[i]).decode('utf-8')


def contexts(n):
    tok = Tokenizer(asset('tokenizer.json'))
    require(digest(TEXT) == TEXT_SHA, 'Wrong texts')
    texts = [json.loads(l)['text'] for l in TEXT.read_text('utf-8').splitlines()[:n]]
    sequences = [tok.encode(t) for t in texts]
    require(len(sequences) == n and min(map(len,sequences)) > NCTX, 'Insufficient tokens')
    tokens = np.array([s[:NCTX+1] for s in sequences], dtype=np.int64)
    x, y = tokens[:,:NCTX], tokens[:,NCTX]
    require(len(np.unique(x,axis=0)) == n, 'Repeated contexts')
    return tok, x, y


def layer_shapes(c):
    d = c['hidden_size']
    f = c['intermediate_size']
    g = (d // c['num_attention_heads']) * c['num_key_value_heads']
    return {'input_layernorm':(d,), 'post_attention_layernorm':(d,),
            'self_attn.q_proj':(d,d), 'self_attn.k_proj':(g,d),
            'self_attn.v_proj':(g,d), 'self_attn.o_proj':(d,d),
            'mlp.gate_proj':(f,d), 'mlp.up_proj':(f,d), 'mlp.down_proj':(d,f)}


def weights(path):
    require(digest(path) == MODEL_SHA, 'Model SHA256 does not match expected SmolLM2-135M')
    cfg = ROOT / 'config.json'
    if cfg.is_file():
        received = json.loads(cfg.read_bytes())
        for key,value in CONFIG.items():
            require(received.get(key) == value, 'Config', key, received.get(key), value)
    with path.open('rb') as f:
        hs, = struct.unpack('<Q', f.read(8))
        require(0 < hs < 1_000_000, 'Safetensors header size')
        header = json.loads(f.read(hs))
    header.pop('__metadata__', None)
    data = np.memmap(path, dtype='<u2', offset=8+hs, mode='r')
    def load(name, shape):
        meta = header.pop(name + '.weight')
        start, end = meta['data_offsets']
        require(meta['dtype'] == 'BF16' and tuple(meta['shape']) == shape and
                0 <= start < end <= data.nbytes and start % 2 == 0 and
                end-start == np.prod(shape)*2, 'Tensor', name, meta)
        raw = data[start//2:end//2].astype('<u4')
        raw <<= 16
        arr = raw.view('<f4').reshape(shape).astype(np.float64)
        require(np.isfinite(arr).all(), 'Bad weight', name)
        return arr
    d = CONFIG['hidden_size']
    emb = load('model.embed_tokens', (CONFIG['vocab_size'],d))
    gain = load('model.norm', (d,))
    layers = [{k:load(f'model.layers.{i}.{k}', s) for k,s in layer_shapes(CONFIG).items()}
              for i in range(CONFIG['num_hidden_layers'])]
    if 'lm_head.weight' in header:
        require(np.array_equal(emb, load('lm_head', emb.shape)), 'Untied output head')
    require(not header, 'Unused tensors', list(header))
    return emb, gain, layers


def batch_forward(weights, ids, c):
    """Causal batched inference, last normalized layer before scaling by norm.weight."""
    emb, gain, layers = weights
    b,n = ids.shape
    d = emb.shape[1]
    h,g = c['num_attention_heads'], c['num_key_value_heads']
    k = d // h
    freq = c['rope_theta'] ** (-np.arange(0,k,2) / k)
    phase = np.outer(np.arange(n), freq)[None,:,None,:]
    cosine, sine = np.cos(phase), np.sin(phase)
    mask = np.tri(n, dtype=bool)

    def norm(x):
        return x / np.sqrt(np.mean(x*x,-1,keepdims=True) + c['rms_norm_eps'])

    def project(x, weight, heads, rotate):
        p = (x @ weight.T).reshape(b,n,heads,k)
        if rotate:
            left, right = np.split(p, 2, axis=-1)
            p = np.concatenate((left*cosine-right*sine, right*cosine+left*sine),axis=-1)
        if heads != h:
            p = np.repeat(p,h//heads,axis=2)
        return p.transpose(0,2,1,3)

    x = emb[ids]
    for layer in layers:
        a = norm(x) * layer['input_layernorm']
        q = project(a, layer['self_attn.q_proj'], h, True)
        key = project(a, layer['self_attn.k_proj'], g, True)
        val = project(a, layer['self_attn.v_proj'], g, False)
        dots = np.where(mask, (q @ key.swapaxes(-1,-2)) / np.sqrt(k), -np.inf)
        probs = np.exp(dots-dots.max(-1, keepdims=True))
        probs /= probs.sum(-1,keepdims=True)
        a = (probs @ val).transpose(0,2,1,3).reshape(b,n,d)
        x += a @ layer['self_attn.o_proj'].T
        a = norm(x) * layer['post_attention_layernorm']
        gate = a @ layer['mlp.gate_proj'].T
        hidden = (gate / (1 + np.exp(-gate))) * (a @ layer['mlp.up_proj'].T)
        x += hidden @ layer['mlp.down_proj'].T
    return norm(x[:,-1])


def step_forward(weights, ids, c):
    """Reference sequential pass, separate KV cache, complex RoPE, per-head attention."""
    emb,gain,layers = weights
    d = emb.shape[1]
    nh,ng = c['num_attention_heads'],c['num_key_value_heads']
    k = d // nh
    cache = np.empty((len(layers),2,ng,len(ids),k))
    freqs = np.array([1/c['rope_theta']**(j/(k//2)) for j in range(k//2)])
    def norm(x):
        return x * (d / (x@x + d*c['rms_norm_eps']))**0.5
    output = []
    for pos,token in enumerate(ids):
        power = np.exp(1j*pos*freqs)
        def rotate(x):
            a = x.reshape(-1,2,k//2)
            v = (a[:,0] + 1j*a[:,1]) * power
            return np.hstack((v.real,v.imag))
        x = emb[token].copy()
        for i,l in enumerate(layers):
            y = norm(x) * l['input_layernorm']
            q = rotate(l['self_attn.q_proj'] @ y)
            cache[i,0,:,pos] = rotate(l['self_attn.k_proj'] @ y)
            cache[i,1,:,pos] = (l['self_attn.v_proj'] @ y).reshape(ng,k)
            heads = []
            for j in range(nh):
                keys, values = cache[i,:,j//(nh//ng),:pos+1,:]
                logits = (keys @ q[j]) * k**(-0.5)
                a = np.exp(logits - max(logits))
                heads.append((a @ values)/a.sum())
            x += l['self_attn.o_proj'] @ np.concatenate(heads)
            y = norm(x) * l['post_attention_layernorm']
            z = l['mlp.gate_proj'] @ y
            z *= 0.5 + 0.5*np.tanh(0.5*z)
            x += l['mlp.down_proj'] @ ((l['mlp.up_proj'] @ y)*z)
        output.append(norm(x))
    return np.array(output)


def self_test():
    c = {**CONFIG, 'hidden_size':48, 'intermediate_size':96,
         'num_attention_heads':6, 'num_key_value_heads':2}
    rng = np.random.default_rng(42)
    def rand(s):
        return rng.uniform(.7,1.3,s) if len(s)==1 else rng.normal(0,.1,s)
    wt = (rand((101,48)),rand((48,)),
          [{k:rand(s) for k,s in layer_shapes(c).items()} for _ in range(3)])
    ids = rng.integers(0,101,(3,11))
    ref = np.stack([step_forward(wt, seq, c) for seq in ids])
    pred = np.stack([batch_forward(wt,ids[:,:n+1],c) for n in range(11)],axis=1)
    err = np.max(np.abs(pred-ref))
    require(err < 1e-11, 'Synthetic batch/step', err)
    require(Tokenizer.chunks("I can't! 23 cats\n") == ['I',' can',"'t",'!',' ','2','3',' cats','\n'],
            'Tokenization test')
    print(f'Synthetic batch/step, all 33 positions, max hidden error {err:.3g}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Synthetic checks only')
    parser.add_argument('--tokens', action='store_true', help='Check BPE and print first sequence')
    parser.add_argument('--batch',type=int,default=16)
    args = parser.parse_args()
    require(args.batch >= 1, 'batch')
    self_test()
    if args.test:
        return
    start = time.perf_counter()
    tok,x,y = contexts(48)
    print(f'{len(x)} distinct contexts, first ids {x[0].tolist()}, prefix {tok.decode(x[0])!r}', flush=True)
    if args.tokens:
        return
    wt = weights(asset('model.safetensors'))
    emb,gain,layers = wt
    print('Weights verified. Starting inference.',flush=True)
    U = np.concatenate([batch_forward(wt,x[i:i+args.batch],CONFIG)
                        for i in range(0,len(x),args.batch)])
    W = emb*gain
    Z = U@W.T
    step = step_forward(wt,x[0],CONFIG)
    ref = emb @ (step[-1]*gain)
    e1 = float(np.max(np.abs(step[-1]-U[0])))
    e2 = float(np.max(np.abs(ref-Z[0])))
    e3 = float(np.max(np.abs((U*gain)@emb.T-Z)))
    require(max(e1,e2,e3) < 1e-8 and np.isfinite(Z).all(), 'Numerical check',e1,e2,e3)
    p = np.exp(Z-Z.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    top = np.argmax(p,axis=1)
    params = emb.size+gain.size+sum(a.size for l in layers for a in l.values())
    report = dict(model='HuggingFaceTB/SmolLM2-135M', config=CONFIG,
                  count=int(params), precision='bf16 to float64, no rounding after conversion',
                  model_sha256=MODEL_SHA, tokenizer_sha256=tok.sha,
                  tokenizer_blob=tok.blob, texts_sha256=TEXT_SHA,
                  contexts_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  num_contexts=len(x), length=NCTX, source='TinyStories V2 validation',
                  no_bos=True, max_err_step_hidden=e1, max_err_step_logits=e2,
                  max_err_head_logits=e3, median_peak=float(np.median(p.max(1))),
                  median_entropy=float(np.median(-(p*np.log(p)).sum(1))),
                  correct=int((top==y).sum()), mean_nll=float(-np.log(p[np.arange(len(y)),y]).mean()),
                  elapsed_seconds=time.perf_counter()-start)
    temp = ROOT/'pair.tmp.npz'
    np.savez(temp, W=W, U=U, Z=Z, ids=np.arange(len(x)), context=x, target=y)
    temp.replace(ROOT/'pair.npz')
    (ROOT/'inference.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
