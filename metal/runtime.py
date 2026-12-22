import csv, ctypes as c, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment

here = Path(__file__).resolve().parent
revision = 'cdbee75f17c01a7cc42f958dc650907174af0554'
root = Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots'/revision
clock = time.perf_counter

def fp32(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)

class Radeon:
    def __init__(self, maximum=False, sticky_layers=8):
        self.sticky_layers = sticky_layers
        d = self.lib = c.CDLL(str(here/'project.dylib'))
        d.setup.restype = c.c_char_p
        d.upload.restype = c.c_void_p
        d.upload.argtypes = [c.c_void_p,c.c_int,c.c_int]
        d.multiply.argtypes = [c.c_void_p]*3+[c.c_uint]*3+[c.c_void_p]*2
        self.next_block = {}
        self.following_block = {}
        d.vram16_last_error.restype = c.c_char_p
        d.setup.argtypes = [c.c_bool]
        self.name = d.setup(maximum).decode()
        assert '5500M' in self.name

    def stats(self):
        data = (c.c_uint64*14)()
        self.lib.stats(data)
        names = 'hot_capacity hot_used logical_capacity logical_used resident cold pinned hits misses free_evictions dirty_evictions uploaded downloaded metal_allocated'
        return dict(zip(names.split(), data))

    def matrix(self, bits, sticky=False):
        blocks = []
        for start in range(0,len(bits),16384):
            block = bits[start:start+16384]
            h = self.lib.upload(block.ctypes.data,block.nbytes,sticky)
            if not h:
                raise RuntimeError(self.lib.vram16_last_error())
            blocks.append((h,len(block)))
        def project(x):
            x = np.ascontiguousarray(x,dtype=np.float32)
            m,k = x.shape
            assert k == bits.shape[1] and k%4==0
            outputs = []
            for h,n in blocks:
                y = np.empty((m,n),np.float32)
                if self.lib.multiply(h,x.ctypes.data,y.ctypes.data,k,n,m,self.next_block.get(h),self.following_block.get(h)):
                    raise RuntimeError(self.lib.vram16_last_error())
                outputs.append(y)
            return outputs[0] if len(outputs)==1 else np.concatenate(outputs,axis=1)
        project.handles = [h for h, _ in blocks]
        project.rows = len(bits)
        return project

    def vocab_output(self, x, blocks, quantized):
        x = np.ascontiguousarray(x, dtype=np.float32)
        assert x.shape == (1, 2560)
        handles = (c.c_void_p * len(blocks))(*(h for h, _ in blocks))
        rows = (c.c_uint * len(blocks))(*(n for _, n in blocks))
        output = np.empty((1, sum(rows)), dtype=np.float32)
        self.lib.quant_output.argtypes = [c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_bool]
        status = self.lib.quant_output(handles, rows, len(blocks), x.ctypes.data,
                                       output.ctypes.data, quantized)
        if status:
            raise RuntimeError(f"Vocabulary projection failed {status}")
        return output

    def bf16_vocab(self, bits):
        projection = self.matrix(bits, True)
        blocks = list(zip(projection.handles, (min(16384, len(bits)-i)
                          for i in range(0, len(bits), 16384))))
        return lambda x: self.vocab_output(x, blocks, False)

    def quant_matrix(self, bits):
        blocks = []
        for start in range(0, len(bits), 16384):
            block = bits[start:start+16384]
            rows, cols = block.shape
            assert cols % 64 == 0
            values = fp32(block).reshape(rows, cols//64, 64)
            scales = np.max(np.abs(values), axis=-1)
            scales = np.where(scales == 0, 1, scales/7).astype('<f4')
            codes = np.clip(np.rint(values / scales[...,None]), -7, 7).astype(np.int8)
            codes = (codes + 8).astype(np.uint8).reshape(rows, cols)
            packed = codes[:,0::2] | (codes[:,1::2] << 4)
            storage = np.concatenate([packed, scales.view(np.uint8).reshape(rows,-1)], axis=1)
            handle = self.lib.upload(storage.ctypes.data, storage.nbytes, True)
            if not handle:
                raise RuntimeError(f"Quantized upload failed: {self.lib.vram16_last_error()}")
            blocks.append((handle, rows))
        def project(x):
            x = np.ascontiguousarray(x, dtype=np.float32)
            assert x.shape == (1, bits.shape[1]) and x.shape[1] == 2560
            return self.vocab_output(x, blocks, True)
        project.handles = [h for h, _ in blocks]
        project.blocks = blocks
        return project


    def group(self, x, projections):
        # These Qwen projections each fit in one VRAM16 buffer.
        assert all(len(p.handles) == 1 for p in projections)
        x = np.ascontiguousarray(x, dtype=np.float32)
        m, k = x.shape
        count = len(projections)
        handles = (c.c_void_p * count)(*(p.handles[0] for p in projections))
        rows = (c.c_uint * count)(*(p.rows for p in projections))
        results = [np.empty((m, n), np.float32) for n in rows]
        outputs = (c.c_void_p * count)(*(y.ctypes.data for y in results))
        self.lib.multiply_group.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_uint, c.c_void_p, c.c_uint, c.c_uint]
        status = self.lib.multiply_group(handles, x.ctypes.data, outputs, k, rows, m, count)
        if status:
            raise RuntimeError(f"Grouped Metal projection failed ({status}): {self.lib.vram16_last_error()}")
        return results


def tensors():
    for path in sorted(root.glob('*.safetensors')):
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8),'little')
            header = json.loads(f.read(size))
        for key,item in header.items():
            if key=='__metadata__':
                continue
            assert item['dtype']=='BF16'
            yield key.removesuffix('.weight'),np.memmap(path,'<u2','r',8+size+item['data_offsets'][0],tuple(item['shape']))

def split_runner(gpu, weights, layers, tuned, quantized, mixed):
    matrices = ('self_attn.q', 'self_attn.k', 'self_attn.v', 'self_attn.o',
                'mlp.gate', 'mlp.up', 'mlp.down')
    norms = ('input_layernorm', 'self_attn.q_norm', 'self_attn.k_norm', 'post_attention_layernorm')
    handles, scales = [], []
    for i in range(layers):
        prefix = f'model.layers.{i}.'
        for name in matrices:
            handles.extend(weights[prefix+name+'_proj'].handles)
        scales.extend(weights[prefix+name].ctypes.data for name in norms)
    assert len(handles) == layers * 7
    buffers = (c.c_void_p * len(handles))(*handles)
    angles = np.arange(1024)[:,None]*5000000.0**(-np.arange(64)/64)
    rope = np.stack([np.cos(angles),np.sin(angles)],axis=-1).astype('f')
    gpu.lib.init_split.argtypes = [c.c_void_p,c.c_void_p,c.c_uint,c.c_bool,c.c_bool,c.c_bool]
    gpu.lib.split_forward.argtypes = [c.c_void_p,c.c_void_p,c.c_uint,c.c_uint]
    status = gpu.lib.init_split((c.c_void_p * len(scales))(*scales),rope.ctypes.data,layers,tuned,quantized,mixed)
    if status:
        raise RuntimeError(f"Metal split setup failed {status}")
    def execute(x, offset):
        assert x.flags.c_contiguous and x.dtype == np.float32 and x.shape[1] == 2560
        status = gpu.lib.split_forward(buffers,x.ctypes.data,len(x),offset)
        if status or not np.isfinite(x).all():
            raise RuntimeError(f"Split failed {status}: {gpu.lib.vram16_last_error()}")
    return execute


def load(gpu, layers=0, tuned=True, quantized=False, mixed=False):
    prefixes = tuple(f'model.layers.{i}.' for i in range(layers))
    weights = {}
    for key,bits in tensors():
        if key=='model.embed_tokens':
            weights['embedding'] = bits
        if quantized and key == 'model.embed_tokens':
            weights[key] = gpu.bf16_vocab(bits) if mixed else gpu.quant_matrix(bits)
        elif bits.ndim==1:
            weights[key] = fp32(bits)
        elif gpu and (not layers or key.startswith(prefixes)):
            if mixed and key.startswith(('model.layers.34.', 'model.layers.35.')):
                weights[key] = gpu.matrix(bits, True)
            elif quantized:
                weights[key] = gpu.quant_matrix(bits)
            else:
                weights[key] = gpu.matrix(bits,key.startswith(tuple(f'model.layers.{i}.' for i in range(gpu.sticky_layers))))
        else:
            weights[key] = lambda x,w=fp32(bits): x @ w.T
    if layers:
        weights['_split'] = split_runner(gpu, weights, layers, tuned, quantized, mixed)
        weights['_gpu_layers'] = layers
    if gpu and gpu.grouped:
        weights['_group'] = gpu.group
    return weights

def schedule_prefetch(gpu, weights, depth=1):
    # Follow forward() order across projection, layer and vocabulary block boundaries.
    projections = ('self_attn.q', 'self_attn.k', 'self_attn.v', 'self_attn.o',
                   'mlp.gate', 'mlp.up', 'mlp.down')
    order = []
    for layer in range(36):
        for name in projections:
            order.extend(weights[f'model.layers.{layer}.{name}_proj'].handles)
    order.extend(weights['model.embed_tokens'].handles)
    gpu.next_block = dict(zip(order, order[1:]))
    if depth == 2:
        gpu.following_block = dict(zip(order, order[2:]))


def norm(x,w):
    return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)*w

def forward(ids,offset,cache,weights):
    x = fp32(weights['embedding'][ids])
    count = len(ids)
    if count == 1 and '_token' in weights:
        return weights['_token'](x, offset)
    positions = offset+np.arange(count)
    angles = positions[:,None,None]*5000000.0**(-np.arange(64)/64)
    cos,sin = np.cos(angles).astype('f'),np.sin(angles).astype('f')
    def rotate(t):
        a,b = np.split(t,2,axis=-1)
        return np.concatenate([a*cos-b*sin,b*cos+a*sin],axis=-1)
    first_layer = 0
    if '_split' in weights:
        weights['_split'](x, offset)
        first_layer = weights['_gpu_layers']
    for layer in range(first_layer,36):
        prefix = f'model.layers.{layer}.'
        def weight(name):
            return weights[prefix+name]
        h = norm(x,weight('input_layernorm'))
        def heads(name):
            return weight('self_attn.'+name+'_proj')(h).reshape(count,-1,128)
        if '_group' in weights:
            q_raw, k_raw, v_raw = weights['_group'](h, [weight('self_attn.'+n+'_proj') for n in ('q','k','v')])
            q_head, k_head, v_head = (a.reshape(count,-1,128) for a in (q_raw,k_raw,v_raw))
        else:
            q_head, k_head, v_head = (heads(n) for n in ('q','k','v'))
        q = rotate(norm(q_head,weight('self_attn.q_norm')))
        k = rotate(norm(k_head,weight('self_attn.k_norm')))
        v = v_head
        if offset:
            old_k,old_v = cache[layer]
            k,v = np.concatenate([old_k,k]),np.concatenate([old_v,v])
        cache[layer] = k,v
        q = q.reshape(count,8,4,128).transpose(1,2,0,3)
        scores = (q @ k.transpose(1,2,0)[:,None])*np.float32(128**-0.5)
        if count>1:
            scores[:,:,np.arange(len(k))[None,:]>positions[:,None]] = -np.inf
        probs = np.exp(scores-scores.max(axis=-1,keepdims=True))
        probs /= probs.sum(axis=-1,keepdims=True)
        context = probs @ v.transpose(1,0,2)[:,None]
        x += weight('self_attn.o_proj')(context.transpose(2,0,1,3).reshape(count,-1))
        h = norm(x,weight('post_attention_layernorm'))
        if '_group' in weights:
            gate, up = weights['_group'](h, [weight('mlp.gate_proj'), weight('mlp.up_proj')])
        else:
            gate, up = weight('mlp.gate_proj')(h), weight('mlp.up_proj')(h)
        hidden = gate/(1+np.exp(-gate))*up
        x += weight('mlp.down_proj')(hidden)
    logits = weights['model.embed_tokens'](norm(x[-1:],weights['model.norm']))
    assert np.isfinite(logits).all()
    return int(logits.argmax())

def run(project,mode, suffix=""):
    sys.path.insert(0,str(project/'src'))
    from prompts import build_messages
    with (project/'data/processed/en_test_200.csv').open() as f:
        row = next(csv.DictReader(f))
    assert row['sample_id']=='en_000'
    tokenizer = Tokenizer.from_file(str(root/'tokenizer.json')).compile()
    template = json.loads((root/'tokenizer_config.json').read_text())['chat_template']
    prompt = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(template).render(
        messages=build_messages(row['text'],'en'),add_generation_prompt=True)
    ids = tokenizer.encode(prompt,add_special_tokens=False).ids
    print(mode,len(ids),prompt[:80],prompt[-60:],flush=True)
    if mode=='prompt':
        return
    layers = 36 if mode in ("int4","int4mixed") else (int(mode[5:].removesuffix("base")) if mode.startswith('split') else 0)
    priority = layers or (12 if mode in ('max12','prefetch12','double12','group12') else 8)
    gpu = Radeon(mode != 'vram16', priority) if mode not in ('cpu','cpu_repeat','cpu_split') else None
    if gpu:
        gpu.grouped = mode == "group12"
    t = clock()
    weights = load(gpu, layers, tuned=not mode.endswith("base"), quantized=mode in ("int4","int4mixed"), mixed=mode=="int4mixed")
    if mode in ("prefetch12", "double12"):
        schedule_prefetch(gpu, weights, 2 if mode == "double12" else 1)
    load_s = clock()-t
    print('loaded',load_s,flush=True)
    cache = {}
    generated = []
    stats = [gpu.stats()] if gpu else []
    start = clock()
    token = forward(ids,0,cache,weights)
    first = clock()
    if gpu:
        stats.append(gpu.stats())
    while True:
        generated.append(token)
        if token in [151643,151645] or len(generated)==64:
            break
        token = forward([token],len(ids)+len(generated)-1,cache,weights)
    end = clock()
    if gpu:
        stats.append(gpu.stats())
    result = dict(mode=mode,revision=revision,sample=row['sample_id'],title=row['title'],
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_tokens=len(ids),
        output_ids=generated,summary=tokenizer.decode(generated),load_s=load_s,
        first_token_s=first-start,total_s=end-start,decode_tokens_s=(len(generated)-1)/(end-first),
        device=gpu.name if gpu else 'CPU Accelerate',stats=stats)
    if gpu and len(generated)>1:
        result['uploaded_bytes_per_decode_step']=(stats[2]['uploaded']-stats[1]['uploaded'])/(len(generated)-1)
    print(result,flush=True)
    (here/(mode+suffix+'.json')).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    output_suffix = "_reverse" if "--reverse" in sys.argv[2:] else ""
    for mode in sys.argv[2:]:
        if mode == "--reverse":
            continue
        assert mode in ('cpu','vram16','prompt','max8','max12','prefetch12','cpu_repeat','double12','group12','cpu_split','split12','split13','split14','split15','split15base','int4','int4mixed')
        run(Path(sys.argv[1]),mode, suffix=output_suffix)
