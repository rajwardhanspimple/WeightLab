"""Build a reproducible small MoE and measure its real routing events (Python 3.10+, stdlib).
Designed for tests, not for conclusions about a trained language model.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import struct
import sys
from observe import RuntimeTrace

E, H, W, K = 6, 6, 8, 2
if len(sys.argv) != 2:
    raise SystemExit('Usage: python3 scripts/research/tiny_moe.py NEW_OUTPUT_DIRECTORY')
DIR = Path(sys.argv[1])
DIR.mkdir(parents=True, exist_ok=False)


def encode(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def save(name, obj):
    (DIR / name).write_bytes(encode(obj) + b'\n')


def sha(x):
    return hashlib.sha256(x).hexdigest()


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def matrix(rng, rows, cols):
    return [[f32(rng.normalvariate(0, .44)) for _ in range(cols)] for _ in range(rows)]


def make_experts():
    rng = random.Random(768)
    return [{'gate':matrix(rng, W, H), 'up':matrix(rng, W, H), 'down':matrix(rng, H, W)} for _ in range(E)]


EXPERTS = make_experts()
ROUTER = [[float(i == j) for j in range(H)] for i in range(E)]


def build(prefix, dtype='F32', stacked=False, parent=None):
    header = {'__metadata__':{'format':'pt'}}
    if parent:
        header['__metadata__']['weightlab_parent_sha256'] = parent
    payload = bytearray()

    def put(name, tensor, shape, kind):
        start = len(payload)
        for m in tensor:
            for row in m:
                for v in row:
                    if kind == 'F32':
                        payload.extend(struct.pack('<f',v))
                    else:
                        bits = struct.unpack('<I',struct.pack('<f',v))[0]
                        payload.extend(struct.pack('<H',(bits + 32767 + ((bits >> 16) & 1)) >> 16))
        header['model.layers.0.mlp.'+name] = dict(shape=shape,dtype=kind,data_offsets=[start,len(payload)])

    put('gate.weight',[ROUTER],[E,H],'F32')
    for role in ('gate','up','down'):
        layers = [x[role] for x in EXPERTS]
        shape = [len(layers[0]),len(layers[0][0])]
        if stacked:
            put('experts.'+role+'_proj.weight',layers,[E]+shape,dtype)
        else:
            for i, m in enumerate(layers):
                put(f'experts.{i}.{role}_proj.weight',[m],shape,dtype)
    text = encode(header)
    text += b' '*(-len(text)%8)
    data = struct.pack('<Q',len(text)) + text + payload
    (DIR / (prefix+'.safetensors')).write_bytes(data)
    context = dict(schema='weightlab.binding/2', profile='swiglu-v1', checkpoint='weightlab/observatory-small',
                   revision='deterministic-768-v1', sha256=sha(data), basisSha256=sha(b'identity-six-basis-v1'),
                   layer=0, expertIds=list(range(E)), topK=K, hidden=H, intermediate=W, precision=dtype,
                   layout='stacked' if stacked else 'split', router='softmax-topk-renorm')
    save(prefix+'.binding.json',context)
    return context


def mv(m, x):
    return [math.fsum(a*b for a,b in zip(row,x)) for row in m]


def expert(m, x):
    gated = [g/(1+math.exp(-g))*u for g,u in zip(mv(m['gate'], x), mv(m['up'],x))]
    return mv(m['down'],gated)


def forward(x, omit=()):
    logits = mv(ROUTER, x)
    routed = sorted(set(range(E))-set(omit), key=lambda index: -logits[index])[:K]
    weights = [math.exp(logits[i]) for i in routed]
    gates = [w/sum(weights) for w in weights]
    outputs = [expert(EXPERTS[i],x) for i in routed]
    return routed, gates, outputs, [sum(w*v for w,v in zip(gates,col)) for col in zip(*outputs)]


def generate(seed, n):
    rng = random.Random(seed)
    return [[f32(rng.normalvariate(0,1)) for _ in range(H)] for _ in range(n)]


def run():
    source = build('small')
    build('derived','BF16',True,source['sha256'])
    build('repacked','F32',True,source['sha256'])
    samples = generate(42, 384)
    test = generate(43, 128)
    run_meta = dict(datasetSha256=sha(encode(samples)),collector='stdlib-swiglu/1',seed=42,
                    sample='nonpadding-routed',gates='effective-post-router',norms='expert-output-l2-pre-gate')
    save('run.json',run_meta)
    result = []
    with RuntimeTrace(DIR/'routes.jsonl',source,run_meta) as trace:
        for x in samples:
            ids,gates,outputs,_ = forward(x)
            trace.observe(ids,gates,outputs)
            row = [0.0]*E
            for i,w,y in zip(ids,gates,outputs):
                row[i] = w*math.dist(y,[0.]*H)
            result.append((ids,row))
    # Independent dense oracle: do not reuse the TypeScript accumulator or its normalization.
    counts = [sum(i in ids for ids,_ in result) for i in range(E)]
    reap = [math.fsum(row[i] for _,row in result)/counts[i] for i in range(E)]
    joint = [sum(i in ids and j in ids for ids,_ in result) for i in range(E) for j in range(E)]
    products = [math.fsum(r[i]*r[j] for _,r in result) for i in range(E) for j in range(E)]
    conditional = [x/c if c else None for x,c in zip(products,joint)]
    all_tokens = [x/len(samples) for x in products]
    def solve(f):
        def cost(pair):
            return sum(f[i*E+j] for i in pair for j in pair)
        return min(itertools.combinations(range(E),2),key=cost)
    groups = dict(reap=sorted(range(E),key=lambda i:reap[i])[:2],
                  frequency=sorted(range(E),key=lambda i:counts[i])[:2],
                  hopeAll=solve(all_tokens),hopeConditional=solve(conditional),
                  random=random.Random(764).sample(range(E),2), untouched=[])
    outputs = [forward(x)[3] for x in test]
    def rmse(omit):
        return math.sqrt(sum(math.dist(y,forward(x,omit)[3])**2 for x,y in zip(test,outputs))/(H*len(test)))
    save('oracle.json',dict(counts=counts,reap=reap,pairs=joint,conditional=conditional,allTokens=all_tokens,
                             groups=groups,heldOutOutputRMSE={k:rmse(v) for k,v in groups.items()},
                             calibrationTokens=len(samples),heldOutTokens=len(test),heldOutSha256=sha(encode(test))))


if __name__ == '__main__':
    run()

