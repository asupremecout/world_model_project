// Dream driving: VAE decoder + LSTM dynamics, both on WebGPU.
//
// Per frame:
//   action + z_t  ->  LSTM  ->  327 numbers  ->  sample z_{t+1}  ->  decoder  ->  frame
// The loop is intentionally serial: every number on screen comes from the
// weights and from what you pressed last frame.

const LATENT = 32;
const HIDDEN = 256;
const ACTIONS = 3;
const GAUSS = 5;
const LOGITS = 2 * LATENT * GAUSS + GAUSS + 2;   // 327 head outputs
const LOGIT_BYTES = 4 * LOGITS;
// CarRacing action space: steer in [-1, 1], gas in [0, 1], brake in [0, 1]
const ACT_LOW = [-1, 0, 0];
const ACT_HIGH = [1, 1, 1];
// bumped together with the script tag in index.html so a reload picks up
// edited shaders instead of the browser cache
const V = '?v=15';

const statusEl = document.getElementById('status');
const canvas = document.getElementById('screen');
const startBtn = document.getElementById('start');
const nextBtn = document.getElementById('next');
const barHint = document.getElementById('barHint');
const modelNote = document.getElementById('modelNote');
const footNote = document.getElementById('footNote');

const ui = {
  tau: document.getElementById('tau'),
  model: document.getElementById('model'),
  driver: document.getElementById('driver'),
  tauval: document.getElementById('tauval'),
  frames: document.getElementById('frames'),
  fps: document.getElementById('fps'),
  reward: document.getElementById('reward'),
  done: document.getElementById('done'),
};

const keys = new Set();
let paused = true;
let started = false;
let frameCount = 0;
let lastTick = performance.now();
let fpsAvg = 0;

const zState = new Float32Array(LATENT);   // current latent
const xState = new Float32Array(LATENT + ACTIONS); // [action, z] as the LSTM expects

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

const MODEL_NOTES = {
  lstm: 'LSTM + MDN：2018 年论文原版，用 LSTM 预测下一帧隐变量。',
  transformer: 'Transformer：把 LSTM 换成因果自注意力，预测同一件事。',
};

const FOOT_NOTES = {
  lstm: '权重来自本仓库的 CarRacing-v0 复现。698.2 分是训练好的控制器在真实环境里跑 20 个赛道得到的平均分（闭环评估）；这个页面不接入真实环境，画面是模型从一张真实截图开始逐帧生成的（开环），所以页面上没有得分。',
  transformer: '权重来自本仓库的 CarRacing-v0 复现。689.1 分是训练好的控制器在真实环境里跑 20 个赛道得到的平均分（闭环评估）；这个页面不接入真实环境，画面是模型从一张真实截图开始逐帧生成的（开环），所以页面上没有得分。',
};

// ---------------------------------------------------------------- shaders

async function loadShader(device, path, label) {
  const res = await fetch(path + V);
  if (!res.ok) throw new Error(`cannot load ${path}`);
  const code = await res.text();
  return device.createShaderModule({ code, label });
}

async function buildPipelines(device) {
  const matvec = await loadShader(device, 'shaders/matvec.wgsl', 'matvec');
  const deconv = await loadShader(device, 'shaders/deconv.wgsl', 'deconv');
  const lstm = await loadShader(device, 'shaders/lstm.wgsl', 'lstm');
  const matmul = await loadShader(device, 'shaders/matmul.wgsl', 'matmul');
  const ln = await loadShader(device, 'shaders/ln.wgsl', 'ln');
  const embed = await loadShader(device, 'shaders/embed.wgsl', 'embed');
  const attnScores = await loadShader(device, 'shaders/attn_scores.wgsl', 'attn_scores');
  const attnCtx = await loadShader(device, 'shaders/attn_ctx.wgsl', 'attn_ctx');
  const pack = await loadShader(device, 'shaders/pack.wgsl', 'pack');
  const blit = await loadShader(device, 'shaders/blit.wgsl', 'blit');

  return {
    matvec: device.createComputePipeline({ layout: 'auto', compute: { module: matvec, entryPoint: 'main' } }),
    deconv: device.createComputePipeline({ layout: 'auto', compute: { module: deconv, entryPoint: 'main' } }),
    lstm: device.createComputePipeline({ layout: 'auto', compute: { module: lstm, entryPoint: 'main' } }),
    matmul: device.createComputePipeline({ layout: 'auto', compute: { module: matmul, entryPoint: 'main' } }),
    ln: device.createComputePipeline({ layout: 'auto', compute: { module: ln, entryPoint: 'main' } }),
    embed: device.createComputePipeline({ layout: 'auto', compute: { module: embed, entryPoint: 'main' } }),
    attnScores: device.createComputePipeline({ layout: 'auto', compute: { module: attnScores, entryPoint: 'main' } }),
    attnCtx: device.createComputePipeline({ layout: 'auto', compute: { module: attnCtx, entryPoint: 'main' } }),
    pack: device.createComputePipeline({ layout: 'auto', compute: { module: pack, entryPoint: 'main' } }),
    blit: device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: blit, entryPoint: 'vs' },
      fragment: { module: blit, entryPoint: 'fs', targets: [{ format: 'bgra8unorm' }] },
      primitive: { topology: 'triangle-list' },
    }),
  };
}

// ---------------------------------------------------------------- buffers

function storageBuffer(device, floats, label) {
  const buf = device.createBuffer({
    size: Math.max(16, Math.ceil(floats * 4 / 16) * 16),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    label,
  });
  return buf;
}

function uniformBuffer(device, dataU32, label) {
  const buf = device.createBuffer({
    size: Math.max(16, Math.ceil(dataU32.length * 4 / 16) * 16),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label,
  });
  device.queue.writeBuffer(buf, 0, new Uint32Array(dataU32));
  return buf;
}

// ---------------------------------------------------------------- weights

async function loadWeights(device) {
  const makeTensor = (data, label) => {
    const buf = device.createBuffer({
      size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      label,
    });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  };

  try {
    const res = await fetch('weights.json' + V);
    if (!res.ok) throw new Error('missing weights.json');
    const manifest = await res.json();
    const bin = await (await fetch('weights.bin' + V)).arrayBuffer();
    const index = new Map();
    for (const t of manifest.tensors) {
      // one buffer per tensor: storage binding offsets are not used, so no
      // 256-byte alignment constraints to worry about
      const bytes = new Float32Array(bin, t.offset * 4, t.count);
      index.set(t.name, {
        buffer: makeTensor(bytes, t.name),
        count: t.count,
        shape: t.shape,
        data: bytes,   // kept on the CPU side for the controller
      });
    }
    return { index, real: true };
  } catch (err) {
    const shapes = {
      'vae.decoder.fc1.weight': [1024, 32],
      'vae.decoder.fc1.bias': [1024],
      'vae.decoder.deconv1.weight': [1024, 128, 5, 5],
      'vae.decoder.deconv1.bias': [128],
      'vae.decoder.deconv2.weight': [128, 64, 5, 5],
      'vae.decoder.deconv2.bias': [64],
      'vae.decoder.deconv3.weight': [64, 32, 6, 6],
      'vae.decoder.deconv3.bias': [32],
      'vae.decoder.deconv4.weight': [32, 3, 6, 6],
      'vae.decoder.deconv4.bias': [3],
      'rnn.weight_ih': [1024, 35],
      'rnn.bias_ih': [1024],
      'rnn.weight_hh': [1024, 256],
      'rnn.bias_hh': [1024],
      'gmm_linear.weight': [327, 256],
      'gmm_linear.bias': [327],
      'ctrl.lstm.weight': [3, 288],
      'ctrl.lstm.bias': [3],
      'ctrl.transformer.weight': [3, 288],
      'ctrl.transformer.bias': [3],
    };
    const index = new Map();
    for (const [name, shape] of Object.entries(shapes)) {
      const count = shape.reduce((a, b) => a * b, 1);
      const data = new Float32Array(count);
      for (let i = 0; i < count; i += 1) data[i] = (Math.random() - 0.5) * 0.08;
      index.set(name, { buffer: makeTensor(data, name), count, shape, data });
    }
    return { index, real: false, error: err };
  }
}

function weightSlice(weights, name) {
  const t = weights.index.get(name);
  if (!t) throw new Error(`missing tensor ${name}`);
  return t;
}

// ---------------------------------------------------------------- model

function createModel(device, pipelines, weights) {
  const b = (n, label) => storageBuffer(device, n, label);

  const bufs = {
    z: b(LATENT, 'z'),
    x: b(LATENT + ACTIONS, 'x'),
    h: b(HIDDEN, 'h'),
    cA: b(HIDDEN, 'cA'),
    cB: b(HIDDEN, 'cB'),
    gIh: b(4 * HIDDEN, 'gIh'),
    gHh: b(4 * HIDDEN, 'gHh'),
    logits: b(2 * LATENT * GAUSS + GAUSS + 2, 'logits'),
    fc1: b(1024, 'fc1'),
    d1: b(128 * 5 * 5, 'd1'),
    d2: b(64 * 13 * 13, 'd2'),
    d3: b(32 * 30 * 30, 'd3'),
    d4: b(3 * 64 * 64, 'd4'),
  };

  const texture = device.createTexture({
    size: [64, 64],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });

  const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

  const matvec = (xBuf, wName, bName, yBuf, nIn, nOut, act) => {
    const w = weightSlice(weights, wName);
    const bias = weightSlice(weights, bName);
    const ub = uniformBuffer(device, [nIn, nOut, act, 0], `u-${wName}`);
    const bg = device.createBindGroup({
      layout: pipelines.matvec.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ub } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: w.buffer } },
        { binding: 3, resource: { buffer: bias.buffer } },
        { binding: 4, resource: { buffer: yBuf } },
      ],
    });
    return { bg, count: nOut, kind: 'matvec' };
  };

  const deconv = (xBuf, wName, bName, yBuf, cfg) => {
    const w = weightSlice(weights, wName);
    const bias = weightSlice(weights, bName);
    const ub = uniformBuffer(device, [
      cfg.inC, cfg.outC, cfg.inH, cfg.inW,
      cfg.outH, cfg.outW, cfg.k, cfg.stride,
      cfg.act, 0, 0, 0,
    ], `u-${wName}`);
    const bg = device.createBindGroup({
      layout: pipelines.deconv.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ub } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: w.buffer } },
        { binding: 3, resource: { buffer: bias.buffer } },
        { binding: 4, resource: { buffer: yBuf } },
      ],
    });
    return { bg, count: cfg.outC * cfg.outH * cfg.outW, kind: 'deconv' };
  };

  const gmm = matvec(bufs.h, 'gmm_linear.weight', 'gmm_linear.bias', bufs.logits, HIDDEN, 2 * LATENT * GAUSS + GAUSS + 2, 0);
  const ih = matvec(bufs.x, 'rnn.weight_ih', 'rnn.bias_ih', bufs.gIh, LATENT + ACTIONS, 4 * HIDDEN, 0);
  const hh = matvec(bufs.h, 'rnn.weight_hh', 'rnn.bias_hh', bufs.gHh, HIDDEN, 4 * HIDDEN, 0);

  const lstmUniform = uniformBuffer(device, [HIDDEN, 0, 0, 0], 'u-lstm');

  // The LSTM writes c in place, so two buffers are used alternately.
  const lstmBindings = (cin, cout) => device.createBindGroup({
    layout: pipelines.lstm.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: lstmUniform } },
      { binding: 1, resource: { buffer: bufs.gIh } },
      { binding: 2, resource: { buffer: bufs.gHh } },
      { binding: 3, resource: { buffer: cin } },
      { binding: 4, resource: { buffer: cout } },
      { binding: 5, resource: { buffer: bufs.h } },
    ],
  });
  const lstmAB = lstmBindings(bufs.cA, bufs.cB);
  const lstmBA = lstmBindings(bufs.cB, bufs.cA);

  const decode = [
    matvec(bufs.z, 'vae.decoder.fc1.weight', 'vae.decoder.fc1.bias', bufs.fc1, LATENT, 1024, 1),
    deconv(bufs.fc1, 'vae.decoder.deconv1.weight', 'vae.decoder.deconv1.bias', bufs.d1,
      { inC: 1024, outC: 128, inH: 1, inW: 1, outH: 5, outW: 5, k: 5, stride: 2, act: 1 }),
    deconv(bufs.d1, 'vae.decoder.deconv2.weight', 'vae.decoder.deconv2.bias', bufs.d2,
      { inC: 128, outC: 64, inH: 5, inW: 5, outH: 13, outW: 13, k: 5, stride: 2, act: 1 }),
    deconv(bufs.d2, 'vae.decoder.deconv3.weight', 'vae.decoder.deconv3.bias', bufs.d3,
      { inC: 64, outC: 32, inH: 13, inW: 13, outH: 30, outW: 30, k: 6, stride: 2, act: 1 }),
    deconv(bufs.d3, 'vae.decoder.deconv4.weight', 'vae.decoder.deconv4.bias', bufs.d4,
      { inC: 32, outC: 3, inH: 30, inW: 30, outH: 64, outW: 64, k: 6, stride: 2, act: 2 }),
  ];

  const packBg = device.createBindGroup({
    layout: pipelines.pack.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufs.d4 } },
      { binding: 1, resource: texture.createView() },
    ],
  });

  const blitBg = device.createBindGroup({
    layout: pipelines.blit.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: texture.createView() },
      { binding: 1, resource: sampler },
    ],
  });

  const staging = device.createBuffer({
    size: LOGIT_BYTES + 4 * HIDDEN,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    label: 'staging',
  });

  return { bufs, texture, decode, ih, hh, gmm, lstmAB, lstmBA, packBg, blitBg, staging, sampler };
}

// ---------------------------------------------------------------- transformer

const TF = { n: 32, d: 192, heads: 4, hdim: 48, ff: 768, out: 325 + 2 };

function createTransformer(device, pipelines, weights) {
  const b = (n, label) => storageBuffer(device, n, label);
  const bufs = {
    tok: b(TF.n * 35, 'tf-tok'),
    x: b(TF.n * TF.d, 'tf-x'),
    ln: b(TF.n * TF.d, 'tf-ln'),
    qkv: b(TF.n * 3 * TF.d, 'tf-qkv'),
    att: b(TF.heads * TF.n * TF.n, 'tf-att'),
    ctx: b(TF.n * TF.d, 'tf-ctx'),
    ff: b(TF.n * TF.ff, 'tf-ff'),
    out: b(TF.out, 'tf-out'),
    belief: b(HIDDEN, 'tf-belief'),
  };

  const uni = () => device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const bind = (pipeline, entries) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  // generic op: uniform buffer written every step, fixed bind group
  const op = (pipeline, uniBuf, bg, count, fill, wg = 64) => ({
    pipeline, bg, uni: uniBuf, count, fill, wg,
  });

  const ops = [];

  // token embedding
  {
    const u = uni();
    const bg = bind(pipelines.embed, [
      { binding: 0, resource: { buffer: u } },
      { binding: 1, resource: { buffer: bufs.tok } },
      { binding: 2, resource: { buffer: weights.index.get('tf.token_embed.weight').buffer } },
      { binding: 3, resource: { buffer: weights.index.get('tf.token_embed.bias').buffer } },
      { binding: 4, resource: { buffer: weights.index.get('tf.pos_embed').buffer } },
      { binding: 5, resource: { buffer: bufs.x } },
    ]);
    ops.push(op(pipelines.embed, u, bg, (n) => n * TF.d, (buf, n) => {
      device.queue.writeBuffer(buf, 0, new Uint32Array([n, TF.d, 35, 0, 0, 0, 0, 0]));
    }));
  }

  const mat = (xBuf, wName, bName, yBuf, nIn, nOut, act, residual) => {
    const u = uni();
    const bg = bind(pipelines.matmul, [
      { binding: 0, resource: { buffer: u } },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: weights.index.get(wName).buffer } },
      { binding: 3, resource: { buffer: weights.index.get(bName).buffer } },
      { binding: 4, resource: { buffer: yBuf } },
    ]);
    return op(pipelines.matmul, u, bg, (n) => n * nOut, (buf, n) => {
      device.queue.writeBuffer(buf, 0, new Uint32Array([
        nIn, nOut, n, act, 0, 0, residual, 0]));
    });
  };

  const lnOp = (xBuf, yBuf, wName, bName) => {
    const u = uni();
    const bg = bind(pipelines.ln, [
      { binding: 0, resource: { buffer: u } },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: weights.index.get(wName).buffer } },
      { binding: 3, resource: { buffer: weights.index.get(bName).buffer } },
      { binding: 4, resource: { buffer: yBuf } },
    ]);
    return op(pipelines.ln, u, bg, (n) => n, (buf, n) => {
      const raw = new ArrayBuffer(32);
      const u32 = new Uint32Array(raw);
      const f32 = new Float32Array(raw);
      u32[0] = TF.d;
      u32[1] = n;
      u32[2] = 0;
      u32[3] = 0;
      f32[4] = 1e-5;
      device.queue.writeBuffer(buf, 0, raw);
    }, 32);
  };

  const attnOps = () => {
    const u1 = uni();
    const bg1 = bind(pipelines.attnScores, [
      { binding: 0, resource: { buffer: u1 } },
      { binding: 1, resource: { buffer: bufs.qkv } },
      { binding: 2, resource: { buffer: bufs.att } },
    ]);
    const u2 = uni();
    const bg2 = bind(pipelines.attnCtx, [
      { binding: 0, resource: { buffer: u2 } },
      { binding: 1, resource: { buffer: bufs.qkv } },
      { binding: 2, resource: { buffer: bufs.att } },
      { binding: 3, resource: { buffer: bufs.ctx } },
    ]);
    const fill = (buf, n) => device.queue.writeBuffer(buf, 0, new Uint32Array([
      n, TF.heads, TF.hdim, TF.d, n, 0, 0, 0]));
    return [
      op(pipelines.attnScores, u1, bg1, (n) => TF.heads * n, fill, 32),
      op(pipelines.attnCtx, u2, bg2, (n) => n * TF.d, fill),
    ];
  };

  for (let i = 0; i < 2; i += 1) {
    const p = `tf.blocks.${i}.`;
    ops.push(lnOp(bufs.x, bufs.ln, p + 'ln1.weight', p + 'ln1.bias'));
    ops.push(mat(bufs.ln, p + 'attn.qkv.weight', p + 'attn.qkv.bias', bufs.qkv,
      TF.d, 3 * TF.d, 0, 0));
    ops.push(...attnOps());
    ops.push(mat(bufs.ctx, p + 'attn.proj.weight', p + 'attn.proj.bias', bufs.x,
      TF.d, TF.d, 0, 1));
    ops.push(lnOp(bufs.x, bufs.ln, p + 'ln2.weight', p + 'ln2.bias'));
    ops.push(mat(bufs.ln, p + 'mlp.0.weight', p + 'mlp.0.bias', bufs.ff,
      TF.d, TF.ff, 2, 0));
    ops.push(mat(bufs.ff, p + 'mlp.2.weight', p + 'mlp.2.bias', bufs.x,
      TF.ff, TF.d, 0, 1));
  }
  ops.push(lnOp(bufs.x, bufs.ln, 'tf.ln_f.weight', 'tf.ln_f.bias'));

  // heads read only the newest token, at row n-1, and write into one buffer at
  // three different offsets
  const head = (wName, bName, nOut, yOff) => {
    const u = uni();
    const bg = bind(pipelines.matmul, [
      { binding: 0, resource: { buffer: u } },
      { binding: 1, resource: { buffer: bufs.ln } },
      { binding: 2, resource: { buffer: weights.index.get(wName).buffer } },
      { binding: 3, resource: { buffer: weights.index.get(bName).buffer } },
      { binding: 4, resource: { buffer: bufs.out } },
    ]);
    return op(pipelines.matmul, u, bg, () => nOut, (buf, n) => {
      device.queue.writeBuffer(buf, 0, new Uint32Array([
        TF.d, nOut, 1, 0, (n - 1) * TF.d, yOff, 0, 0]));
    });
  };

  const forward = [
    head('tf.gmm_linear.weight', 'tf.gmm_linear.bias', 325, 0),
    head('tf.reward_linear.weight', 'tf.reward_linear.bias', 1, 325),
    head('tf.terminal_linear.weight', 'tf.terminal_linear.bias', 1, 326),
  ];

  // belief vector handed to the controller: tanh(summary_linear(ln_f out))
  const beliefU = uni();
  const beliefBg = bind(pipelines.matmul, [
    { binding: 0, resource: { buffer: beliefU } },
    { binding: 1, resource: { buffer: bufs.ln } },
    { binding: 2, resource: { buffer: weights.index.get('tf.summary_linear.weight').buffer } },
    { binding: 3, resource: { buffer: weights.index.get('tf.summary_linear.bias').buffer } },
    { binding: 4, resource: { buffer: bufs.belief } },
  ]);
  forward.push(op(pipelines.matmul, beliefU, beliefBg, () => HIDDEN, (buf, n) => {
    device.queue.writeBuffer(buf, 0, new Uint32Array([
      TF.d, HIDDEN, 1, 3, (n - 1) * TF.d, 0, 0, 0]));
  }));

  return { bufs, ops, forward, tok: new Float32Array(TF.n * 35) };
}

// ---------------------------------------------------------------- controller

// a = fc([z; h]). models/controller.py is a bare linear layer, no activation,
// and RolloutGenerator feeds its output to the env as is.
function controllerAction(z, h, w, b) {
  const a = new Float32Array(ACTIONS);
  const rowLen = LATENT + HIDDEN;
  for (let i = 0; i < ACTIONS; i += 1) {
    let acc = b[i];
    const row = i * rowLen;
    for (let j = 0; j < LATENT; j += 1) acc += w[row + j] * z[j];
    for (let j = 0; j < HIDDEN; j += 1) acc += w[row + LATENT + j] * h[j];
    a[i] = acc;
  }
  return a;
}

// The dynamics model was trained on dataset actions, which data collection
// clips to the action space, but the controller's output is not clipped
// anywhere in the training pipeline and in a dream can leave that range by a
// factor of seven. Whether to clip is decided by the selected dynamics model,
// see the comment in run().
function clipAction(a) {
  const out = new Float32Array(ACTIONS);
  for (let i = 0; i < ACTIONS; i += 1) {
    out[i] = Math.min(ACT_HIGH[i], Math.max(ACT_LOW[i], a[i]));
  }
  return out;
}



function sampleLatent(raw, tau, softplus) {
  const mus = raw.subarray(0, LATENT * GAUSS);
  const logsigma = raw.subarray(LATENT * GAUSS, 2 * LATENT * GAUSS);
  const piRaw = raw.subarray(2 * LATENT * GAUSS, 2 * LATENT * GAUSS + GAUSS);
  const reward = raw[2 * LATENT * GAUSS + GAUSS];
  const doneLogit = raw[2 * LATENT * GAUSS + GAUSS + 1];

  let maxPi = -Infinity;
  for (let k = 0; k < GAUSS; k += 1) maxPi = Math.max(maxPi, piRaw[k]);
  let sum = 0;
  const pi = new Float32Array(GAUSS);
  for (let k = 0; k < GAUSS; k += 1) {
    pi[k] = Math.exp(piRaw[k] - maxPi);
    sum += pi[k];
  }
  for (let k = 0; k < GAUSS; k += 1) pi[k] /= sum;

  let u = Math.random();
  let pick = GAUSS - 1;
  for (let k = 0; k < GAUSS; k += 1) {
    u -= pi[k];
    if (u <= 0) { pick = k; break; }
  }

  const z = new Float32Array(LATENT);
  for (let i = 0; i < LATENT; i += 1) {
    const mu = mus[pick * LATENT + i];
    const rawSigma = logsigma[pick * LATENT + i];
    const sigma = softplus ? Math.log(1 + Math.exp(rawSigma)) + 1e-4 : Math.exp(rawSigma);
    // Box-Muller
    const u1 = Math.max(Math.random(), 1e-7);
    const u2 = Math.random();
    const eps = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    z[i] = mu + tau * sigma * eps;
  }

  return { z, pi, reward, done: 1 / (1 + Math.exp(-doneLogit)) };
}

// ---------------------------------------------------------------- input

const ACTION_KEYS = {
  ArrowUp: 'up', KeyW: 'up',
  ArrowDown: 'down', KeyS: 'down',
  ArrowLeft: 'left', KeyA: 'left',
  ArrowRight: 'right', KeyD: 'right',
};

function readAction() {
  const a = new Float32Array(ACTIONS);
  if (keys.has('left')) a[0] = -1;
  if (keys.has('right')) a[0] = 1;
  if (keys.has('up')) a[1] = 1;
  if (keys.has('down')) a[2] = 0.8;
  return a;
}

// ---------------------------------------------------------------- main

async function run() {
  setStatus('正在启动 WebGPU…');
  if (!navigator.gpu) {
    setStatus('此浏览器不支持 WebGPU，请改用新版 Chrome 或 Edge（113 及以上）。', true);
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    setStatus('找不到可用的 GPU。', true);
    return;
  }
  const device = await adapter.requestDevice();
  device.lost.then((info) => setStatus(`GPU 设备丢失：${info.message}`, true));
  device.addEventListener('uncapturederror', (e) => {
    console.error(e.error);
    setStatus(`GPU 错误：${e.error.message}`, true);
  });

  setStatus('正在编译着色器…');
  const pipelines = await buildPipelines(device);
  setStatus('正在下载模型权重（约 20 MB）…');
  const weights = await loadWeights(device);
  if (!weights.real) {
    const reason = weights.error && weights.error.message ? weights.error.message : '未知错误';
    setStatus(`权重下载失败：${reason}。检查网络后刷新页面。`, true);
    return;
  }
  const model = createModel(device, pipelines, weights);
  const tf = weights.index.has('tf.pos_embed')
    ? createTransformer(device, pipelines, weights) : null;
  const hist = [];
  let useTransformer = !!tf && new URLSearchParams(location.search).get('model') === 'transformer';
  const params = new URLSearchParams(location.search);
  let driver = params.get('driver') === 'manual' ? 'manual' : 'agent';
  // Which dynamics model is selected decides whether the action is clipped to
  // the CarRacing box. The Transformer's controller reacts to an out-of-range
  // action token far more sharply than the LSTM's: measured over 60 steps from
  // 12 real starting frames, keeping the road in view drops from 1.00 to 0.17
  // when the Transformer's raw actions are fed in, while the LSTM is
  // unaffected. There is no UI for this; ?clip=0 or ?clip=1 overrides it.
  let pendingAction = new Float32Array(ACTIONS);
  let seedFramePending = false;

  setStatus('正在准备起始画面…');

  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  // starting latent: a seed that decodes to a driving frame, otherwise noise
  let seeds = null;
  try {
    const res = await fetch('seeds.json' + V);
    if (res.ok) seeds = (await res.json()).seeds;
  } catch (err) { /* optional file */ }
  let seedIndex = 0;

  function applySeed() {
    if (seeds && seeds.length) {
      const s = seeds[seedIndex % seeds.length];
      for (let i = 0; i < LATENT; i += 1) zState[i] = s[i];
    } else {
      for (let i = 0; i < LATENT; i += 1) {
        const u1 = Math.max(Math.random(), 1e-7);
        const u2 = Math.random();
        zState[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    }
    device.queue.writeBuffer(model.bufs.z, 0, zState);
  }
  function ctrlPair() {
    const tag = useTransformer ? 'ctrl.transformer' : 'ctrl.lstm';
    return [weights.index.get(tag + '.weight').data,
            weights.index.get(tag + '.bias').data];
  }

  function resetState() {
    applySeed();
    device.queue.writeBuffer(model.bufs.h, 0, new Float32Array(HIDDEN));
    device.queue.writeBuffer(model.bufs.cA, 0, new Float32Array(HIDDEN));
    device.queue.writeBuffer(model.bufs.cB, 0, new Float32Array(HIDDEN));
    hist.length = 0;
    frameCount = 0;
    seedFramePending = true;
    if (nextBtn) nextBtn.disabled = true;
    if (driver === 'agent') {
      // first action from the seed latent and a zero state, as in a fresh rollout
      const [cw, cb] = ctrlPair();
      pendingAction = controllerAction(zState, new Float32Array(HIDDEN), cw, cb);
    } else {
      pendingAction = new Float32Array(ACTIONS);
    }
  }
  resetState();
  startBtn.disabled = false;
  startBtn.textContent = '开始';
  setStatus('已就绪 · 点「开始」');

  let cFlip = false;
  // ?stats=1 reads the decoder output back and prints its range, to tell a
  // broken shader apart from a model whose output saturates to zero.
  const statsMode = new URLSearchParams(location.search).get('stats') === '1';
  const statsStaging = statsMode ? device.createBuffer({
    size: 3 * 64 * 64 * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  }) : null;
  // ?pattern=1 bypasses the decoder and writes a fixed gradient into the frame
  // buffer. Useful to check the upload/pack/blit path without real weights.
  const patternMode = new URLSearchParams(location.search).get('pattern') === '1';
  if (patternMode) {
    const px = new Float32Array(3 * 64 * 64);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const i = y * 64 + x;
        px[i] = x / 63;
        px[64 * 64 + i] = y / 63;
        px[2 * 64 * 64 + i] = 0.5;
      }
    }
    device.queue.writeBuffer(model.bufs.d4, 0, px);
  }

  // -------------------------------------------------------------- dynamics

  async function readLogits(encoder) {
    device.queue.submit([encoder.finish()]);
    await model.staging.mapAsync(GPUMapMode.READ);
    const raw = new Float32Array(model.staging.getMappedRange().slice(0));
    model.staging.unmap();
    return raw;
  }

  async function dynamicsLstm(action) {
    xState[0] = action[0];
    xState[1] = action[1];
    xState[2] = action[2];
    xState.set(zState, ACTIONS);
    device.queue.writeBuffer(model.bufs.x, 0, xState);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipelines.matvec);
    pass.setBindGroup(0, model.ih.bg);
    pass.dispatchWorkgroups(Math.ceil(model.ih.count / 64));
    pass.setBindGroup(0, model.hh.bg);
    pass.dispatchWorkgroups(Math.ceil(model.hh.count / 64));
    pass.setPipeline(pipelines.lstm);
    pass.setBindGroup(0, cFlip ? model.lstmBA : model.lstmAB);
    pass.dispatchWorkgroups(Math.ceil(HIDDEN / 64));
    pass.setPipeline(pipelines.matvec);
    pass.setBindGroup(0, model.gmm.bg);
    pass.dispatchWorkgroups(Math.ceil(model.gmm.count / 64));
    pass.end();
    encoder.copyBufferToBuffer(model.bufs.logits, 0, model.staging, 0, LOGIT_BYTES);
    encoder.copyBufferToBuffer(model.bufs.h, 0, model.staging, LOGIT_BYTES, 4 * HIDDEN);
    cFlip = !cFlip;
    return readLogits(encoder);
  }

  async function dynamicsTransformer(action) {
    // token is [latent, action] for the transformer, the opposite of the LSTM
    const token = new Float32Array(35);
    token.set(zState, 0);
    token.set(action, LATENT);
    hist.push(token);
    if (hist.length > TF.n) hist.shift();

    const n = hist.length;
    const flat = new Float32Array(TF.n * 35);
    for (let i = 0; i < n; i += 1) flat.set(hist[i], i * 35);
    device.queue.writeBuffer(tf.bufs.tok, 0, flat);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const o of tf.ops.concat(tf.forward)) {
      o.fill(o.uni, n);
      pass.setPipeline(o.pipeline);
      pass.setBindGroup(0, o.bg);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(o.count(n) / o.wg)));
    }
    pass.end();
    encoder.copyBufferToBuffer(tf.bufs.out, 0, model.staging, 0, LOGIT_BYTES);
    encoder.copyBufferToBuffer(tf.bufs.belief, 0, model.staging, LOGIT_BYTES, 4 * HIDDEN);
    return readLogits(encoder);
  }

  // Decode whatever is currently in the latent buffer and present it. The
  // decoder reads model.bufs.z, so the caller has to have written zState first.
  function drawCurrent() {
    const enc2 = device.createCommandEncoder();
    const p2 = enc2.beginComputePass();
    if (!patternMode) {
      for (const op of model.decode) {
        p2.setPipeline(op.kind === 'deconv' ? pipelines.deconv : pipelines.matvec);
        p2.setBindGroup(0, op.bg);
        p2.dispatchWorkgroups(Math.ceil(op.count / 64));
      }
    }
    p2.setPipeline(pipelines.pack);
    p2.setBindGroup(0, model.packBg);
    p2.dispatchWorkgroups(8, 8);
    p2.end();

    if (statsMode) {
      enc2.copyBufferToBuffer(model.bufs.d4, 0, statsStaging, 0, statsStaging.size);
    }

    const view = context.getCurrentTexture().createView();
    const rp = enc2.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    rp.setPipeline(pipelines.blit);
    rp.setBindGroup(0, model.blitBg);
    rp.draw(3);
    rp.end();
    device.queue.submit([enc2.finish()]);
  }

  // Show the starting frame itself before the first dynamics step. Without
  // this the first picture on screen is already one noisy step away from the
  // seed, which hides the fact that the seed is a real encoded frame.
  function renderSeedFrame() {
    drawCurrent();
    ui.frames.textContent = '0';
    ui.reward.textContent = '–';
    ui.done.textContent = '–';
    if (nextBtn) nextBtn.disabled = false;
  }

  async function step() {
    const action = driver === 'agent' ? pendingAction : readAction();
    // The Transformer is only fed actions inside the box it was trained on;
    // the LSTM keeps the controller's raw output, which is what its own
    // evaluation path does.
    const wantClip = params.has('clip') ? params.get('clip') === '1' : useTransformer;
    const fed = wantClip ? clipAction(action) : action;
    const raw = useTransformer
      ? await dynamicsTransformer(fed)
      : await dynamicsLstm(fed);

    const { z, pi, reward, done } = sampleLatent(raw, Number(ui.tau.value), useTransformer);
    zState.set(z);
    device.queue.writeBuffer(model.bufs.z, 0, zState);

    if (driver === 'agent') {
      // next action from the new latent and the state the model just produced,
      // which is the pairing RolloutGenerator uses: a_t = ctrl(z_t, h_t)
      const [cw, cb] = ctrlPair();
      pendingAction = controllerAction(z, raw.subarray(LOGITS, LOGITS + HIDDEN), cw, cb);
    }

    drawCurrent();

    if (statsMode && statsStaging) {
      await statsStaging.mapAsync(GPUMapMode.READ);
      const px = new Float32Array(statsStaging.getMappedRange().slice(0));
      statsStaging.unmap();
      let lo = Infinity;
      let hi = -Infinity;
      let sum = 0;
      for (const v of px) { lo = Math.min(lo, v); hi = Math.max(hi, v); sum += v; }
      setStatus(`d4 min ${lo.toFixed(3)} max ${hi.toFixed(3)} mean ${(sum / px.length).toFixed(3)}`);
    }

    frameCount += 1;
    ui.frames.textContent = String(frameCount);
    ui.reward.textContent = reward.toFixed(2);
    ui.done.textContent = done.toFixed(2);

    // Only measure while the loop is driving itself: a manual step after a
    // pause would otherwise count the time spent paused as a frame interval.
    if (!paused) {
      const now = performance.now();
      const dt = now - lastTick;
      lastTick = now;
      fpsAvg = fpsAvg === 0 ? 1000 / dt : fpsAvg * 0.9 + (1000 / dt) * 0.1;
      ui.fps.textContent = fpsAvg.toFixed(0);
    }
  }

  function togglePause() {
    if (paused) {
      paused = false;
      started = true;
      if (barHint) barHint.hidden = true;
      startBtn.textContent = '暂停';
      lastTick = performance.now();
      setStatus('生成中…');
    } else {
      paused = true;
      startBtn.textContent = '继续';
      setStatus('已暂停');
    }
  }

  let busy = false;
  let failed = false;

  async function doStep() {
    if (busy || failed) return;
    busy = true;
    try {
      await step();
    } catch (err) {
      failed = true;
      setStatus(`生成失败：${err.message}`, true);
    } finally {
      busy = false;
    }
  }

  async function loop() {
    if (failed) return;
    if (seedFramePending) {
      seedFramePending = false;
      try {
        renderSeedFrame();
      } catch (err) {
        failed = true;
        setStatus(`起始画面生成失败：${err.message}`, true);
        return;
      }
      setStatus('起始画面：真实截图经 VAE 编码');
      // hold the starting frame long enough to actually be seen
      await new Promise((resolve) => setTimeout(resolve, 1200));
      if (paused) setStatus(started ? '已暂停' : '已就绪 · 点「开始」');
      else setStatus('生成中…');
    } else if (!paused && !busy) {
      await doStep();
      if (failed) return;
    }
    requestAnimationFrame(loop);
  }

  startBtn.addEventListener('click', togglePause);

  if (nextBtn) {
    nextBtn.addEventListener('click', async () => {
      if (!paused) {
        paused = true;
        startBtn.textContent = '继续';
      }
      while (busy) await new Promise((resolve) => setTimeout(resolve, 16));
      await doStep();
      if (!failed && !seedFramePending) {
        setStatus(started ? `已暂停 · 第 ${frameCount} 帧` : `第 ${frameCount} 帧 · 点「开始」播放`);
      }
    });
  }

  window.addEventListener('keydown', (e) => {
    const tag = e.target && e.target.tagName;
    const inField = tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA';
    const k = ACTION_KEYS[e.code];
    if (k && !inField) { keys.add(k); e.preventDefault(); }
    if (e.code === 'Space') {
      if (tag === 'BUTTON') return;   // let the button handle its own click
      togglePause();
      e.preventDefault();
    }
    if (e.code === 'KeyR' && !inField) {
      seedIndex += 1;
      resetState();
    }
  });
  window.addEventListener('keyup', (e) => {
    const k = ACTION_KEYS[e.code];
    if (k) keys.delete(k);
  });

  ui.tau.addEventListener('input', () => {
    ui.tauval.textContent = Number(ui.tau.value).toFixed(2);
  });
  ui.tauval.textContent = Number(ui.tau.value).toFixed(2);

  function updateModelNote() {
    const key = useTransformer ? 'transformer' : 'lstm';
    if (modelNote) modelNote.textContent = MODEL_NOTES[key];
    if (footNote) footNote.textContent = FOOT_NOTES[key];
  }
  updateModelNote();

  if (tf) {
    ui.model.value = useTransformer ? 'transformer' : 'lstm';
    ui.model.addEventListener('change', () => {
      useTransformer = ui.model.value === 'transformer';
      updateModelNote();
      resetState();
    });
  } else {
    ui.model.disabled = true;
  }

  if (ui.driver) {
    ui.driver.value = driver;
    ui.driver.addEventListener('change', () => {
      driver = ui.driver.value;
      resetState();
    });
  }

  loop();
}

run().catch((err) => setStatus(String(err && err.message ? err.message : err), true));
