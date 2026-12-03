/* stretchy-model.js — modelo 3D elástico para qualquer site.

   COMO USAR NO SEU SITE (2 passos):
   1) Carregue 3 scripts comuns, nesta ordem: three.min.js (r128), GLTFLoader.js (r128, pasta examples/js/loaders) e este arquivo.
   2) Coloque a tag <stretchy-model style="height:420px"></stretchy-model> onde quiser o modelo.

   O modelo e todos os parâmetros (área puxada, rigidez, quique etc.) ficam na constante CONFIG logo abaixo.
   Para usar o seu rosto, preencha CONFIG.modelo com o caminho do .glb (ou use o atributo src na tag).

   Uso avançado (Three.js puro): new StretchyModel(objeto3D, camera, canvas); chame .update(dt) a cada frame.
   Os parâmetros também ficam acessíveis em window.StretchyConfig (para sliders, por exemplo).
   Evento do componente: "impact" (detail.speed). Métodos: el.load(url) e el.setModel(object3D). */
(function () {
'use strict';
const THREE = window.THREE;
if (!THREE || !THREE.GLTFLoader) { console.error('[stretchy-model] carregue three.min.js e GLTFLoader.js antes deste arquivo.'); return; }

/* ============ CONFIGURAÇÃO — ajuste aqui, sem mexer no resto do código ============ */
const CONFIG = {
  modelo: '',          // caminho do seu .glb (vazio = cabeça de exemplo). O atributo src da tag tem prioridade.
  radius: 0.6,         // área puxada: tamanho da região que acompanha o puxão
  stiffness: 90,       // rigidez da mola: maior = volta mais rápido e mais forte
  bounce: 0.7,         // quique: 0 = volta suave, 1 = balança muito antes de parar
  ripple: 1,           // onda de choque depois da batida: 0 desliga, 2 = o dobro
  maxStretch: 3,       // limite do esticão, em múltiplos da área puxada
  ondaAmplitude: 0.07, // altura da onda de choque (em unidades do modelo)
  ondaVelocidade: 2.6, // velocidade com que a onda se espalha
  squash: 0.06,        // achatamento do modelo inteiro na hora da batida
  giroY: 0.5,          // quanto o modelo gira de lado para seguir o cursor (0 = fixo)
  giroX: 0.3,          // quanto o modelo inclina para cima/baixo para seguir o cursor
  onImpact: null       // função opcional chamada na batida: ({ speed }) => { ... }
};
/* ================================================================================= */

const N = 4; // quantos puxões podem acontecer ao mesmo tempo em cada malha

/* A deformação roda na GPU: cada puxão é uma mola amortecida com solução analítica,
   somada no vertex shader. Depois da batida, uma onda de choque percorre a superfície. */
const GLSL = `
uniform float uTime; uniform float uRipple; uniform float uS;
uniform vec3 uC[${N}]; uniform vec3 uD[${N}]; uniform vec4 uP[${N}]; uniform vec4 uQ[${N}];
vec3 stDisp(vec3 p, vec3 n){
  vec3 o = vec3(0.0);
  for(int i=0;i<${N};i++){
    float r = uP[i].x;
    if(r <= 0.0) continue;
    float d = distance(p, uC[i]);
    float t = max(1.0 - d/r, 0.0);
    float w = t*t*(3.0-2.0*t);
    float s = 1.0;
    if(uP[i].y >= 0.0){
      float tt = uTime - uP[i].y;
      float om = uP[i].z; float z = uP[i].w;
      float od = om*sqrt(1.0-z*z);
      s = exp(-z*om*tt)*(cos(od*tt) + z*om/od*sin(od*tt));
      float th = tt - uQ[i].x;
      if(th > 0.0){
        float x = uQ[i].z*th - d*uS;
        if(x > 0.0) o += n*uQ[i].y*uRipple*exp(-1.6*th - 0.5*d*uS - 4.0*x)*sin(12.0*x);
      }
    }
    o += uD[i]*w*s;
  }
  return o;
}
vec3 stNormal(vec3 p, vec3 n){
  float e = 0.01/uS;
  vec3 d0 = stDisp(p,n);
  mat3 J = mat3(1.0) + mat3((stDisp(p+vec3(e,0.,0.),n)-d0)/e, (stDisp(p+vec3(0.,e,0.),n)-d0)/e, (stDisp(p+vec3(0.,0.,e),n)-d0)/e);
  if(abs(determinant(J)) < 1e-3) return n;
  return normalize(transpose(inverse(J))*n);
}
`;

class StretchyModel {
  constructor(root, camera, dom, opts = {}) {
    this.root = root; this.camera = camera; this.dom = dom;
    // as opções herdam do CONFIG: se você mudar o CONFIG depois, o efeito acompanha ao vivo
    this.o = Object.assign(Object.create(CONFIG), opts);
    this.meshes = []; this.ray = new THREE.Raycaster(); this.drag = null;
    this.time = 0; this.sq = 0; this.sqv = 0; this.baseScale = root.scale.clone();
    root.traverse(m => { if (m.isMesh) { this.prepare(m); this.meshes.push(m); } });
    this._d = e => this.down(e); this._m = e => this.move(e); this._u = e => this.up(e);
    dom.addEventListener('pointerdown', this._d); dom.addEventListener('pointermove', this._m);
    dom.addEventListener('pointerup', this._u); dom.addEventListener('pointercancel', this._u);
  }
  prepare(m) {
    const old = Array.isArray(m.material) ? m.material[0] : m.material;
    const mat = new THREE.MeshStandardMaterial({
      color: old.color ? old.color.clone() : 0xffffff, map: old.map || null, normalMap: old.normalMap || null,
      vertexColors: !!old.vertexColors, side: old.side, transparent: old.transparent, opacity: old.opacity,
      roughness: old.roughness !== undefined ? old.roughness : 0.7, metalness: old.metalness || 0
    });
    const arr = c => Array.from({ length: N }, () => new c());
    const u = { uTime: { value: 0 }, uRipple: { value: 1 }, uS: { value: 1 },
      uC: { value: arr(THREE.Vector3) }, uD: { value: arr(THREE.Vector3) },
      uP: { value: arr(THREE.Vector4) }, uQ: { value: arr(THREE.Vector4) } };
    mat.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, u);
      sh.vertexShader = GLSL + sh.vertexShader
        .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nvec3 stD = stDisp(position, normal);\nobjectNormal = stNormal(position, normal);')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed += stD;');
    };
    mat.customProgramCacheKey = () => 'stretchy';
    m.material = mat;
    m.userData.st = { u, ev: Array.from({ length: N }, () => ({ on: false, born: 0 })) };
  }
  setPointer(e) {
    const r = this.dom.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), this.camera);
  }
  down(e) {
    this.setPointer(e);
    const hit = this.ray.intersectObjects(this.meshes, false)[0];
    if (!hit) return;
    const m = hit.object, st = m.userData.st;
    const ws = m.getWorldScale(new THREE.Vector3()).x || 1;
    let k = st.ev.findIndex(v => !v.on);
    if (k < 0) { k = 0; st.ev.forEach((v, i) => { if (v.born < st.ev[k].born) k = i; }); }
    Object.assign(st.ev[k], { on: true, held: true, born: this.time });
    st.u.uC.value[k].copy(m.worldToLocal(hit.point.clone()));
    st.u.uD.value[k].set(0, 0, 0);
    st.u.uP.value[k].set(this.o.radius / ws, -1, 1, 0.5);
    st.u.uS.value = ws;
    const nrm = new THREE.Vector3(); this.camera.getWorldDirection(nrm);
    this.drag = { m, st, k, ws, start: hit.point.clone(), delta: new THREE.Vector3(), worldLen: 0,
      plane: new THREE.Plane().setFromNormalAndCoplanarPoint(nrm, hit.point) };
    this.dom.setPointerCapture(e.pointerId); this.dom.classList.add('drag');
  }
  move(e) {
    const d = this.drag; if (!d) return;
    this.setPointer(e);
    const p = new THREE.Vector3();
    if (!this.ray.ray.intersectPlane(d.plane, p)) return;
    const dw = p.sub(d.start), max = this.o.maxStretch * this.o.radius;
    if (dw.length() > max) dw.setLength(max);
    d.delta.copy(d.m.worldToLocal(d.start.clone().add(dw))).sub(d.m.worldToLocal(d.start.clone()));
    d.worldLen = dw.length();
  }
  up() {
    const d = this.drag; if (!d) return;
    this.drag = null; this.dom.classList.remove('drag');
    const { st, k } = d, ev = st.ev[k];
    const s = Math.min(1, d.worldLen / (this.o.radius * this.o.maxStretch));
    if (d.worldLen < 1e-3) { ev.on = false; st.u.uP.value[k].x = 0; return; }
    const om = Math.sqrt(this.o.stiffness * (1 + 1.2 * s));       // puxou mais, volta mais forte
    const z = Math.max(0.06, 0.75 - 0.65 * this.o.bounce - 0.1 * s); // quique
    const od = om * Math.sqrt(1 - z * z);
    const tImp = (Math.PI - Math.atan(od / (z * om))) / od;        // 1º cruzamento = a batida
    st.u.uP.value[k].set(d.st.u.uP.value[k].x, this.time, om, z);
    st.u.uQ.value[k].set(tImp, this.o.ondaAmplitude * s / d.ws, this.o.ondaVelocidade, 0);
    Object.assign(ev, { held: false, t0: this.time, tImp, om, z, od, fired: false, worldLen: d.worldLen, s });
  }
  update(dt) {
    dt = Math.min(dt, 1 / 30); this.time += dt;
    if (this.drag) this.drag.st.u.uD.value[this.drag.k].lerp(this.drag.delta, 0.4);
    for (const m of this.meshes) {
      const st = m.userData.st;
      st.u.uTime.value = this.time; st.u.uRipple.value = this.o.ripple;
      st.ev.forEach((e, k) => {
        if (!e.on || e.held) return;
        const age = this.time - e.t0;
        if (!e.fired && age >= e.tImp) {
          e.fired = true;
          const sp = e.worldLen * e.om * e.om / e.od * Math.exp(-e.z * e.om * e.tImp) * Math.sin(e.od * e.tImp);
          this.sqv -= Math.min(sp * 1.6, 14) * e.s;               // squash do modelo inteiro
          if (this.o.onImpact) this.o.onImpact({ speed: sp, mesh: m });
        }
        if (age > 9 / (e.z * e.om)) { e.on = false; st.u.uP.value[k].x = 0; }
      });
    }
    this.sqv += (-120 * this.sq - 7 * this.sqv) * dt; this.sq += this.sqv * dt;
    const q = this.sq * this.o.squash, b = this.baseScale; // achatamento elástico do modelo inteiro
    this.root.scale.set(b.x * (1 + q), b.y * (1 - q), b.z * (1 + q));
  }
  get dragging() { return !!this.drag; }
  dispose() {
    const d = this.dom;
    d.removeEventListener('pointerdown', this._d); d.removeEventListener('pointermove', this._m);
    d.removeEventListener('pointerup', this._u); d.removeEventListener('pointercancel', this._u);
  }
}

function createPlaceholderHead() {
  const c = document.createElement('canvas'); c.width = 1024; c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#f0b48a'; g.fillRect(0, 0, 1024, 512);
  for (const dx of [-62, 62]) {
    g.fillStyle = '#fff'; g.beginPath(); g.ellipse(256 + dx, 228, 24, 30, 0, 0, 7); g.fill();
    g.fillStyle = '#2a1d16'; g.beginPath(); g.arc(256 + dx, 234, 12, 0, 7); g.fill();
  }
  g.lineWidth = 10; g.lineCap = 'round'; g.strokeStyle = '#8a3b2a';
  g.beginPath(); g.arc(256, 292, 56, 0.2 * Math.PI, 0.8 * Math.PI); g.stroke();
  g.fillStyle = 'rgba(200,90,70,.35)';
  for (const dx of [-120, 120]) { g.beginPath(); g.arc(256 + dx, 290, 26, 0, 7); g.fill(); }
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 64),
    new THREE.MeshStandardMaterial({ map: new THREE.CanvasTexture(c), roughness: 0.65 }));
  const grp = new THREE.Group(); grp.add(mesh); return grp;
}

class StretchyModelElement extends HTMLElement {
  static get observedAttributes() { return ['src']; } // só o caminho do modelo; o resto fica no CONFIG
  constructor() {
    super();
    this.attachShadow({ mode: 'open' }).innerHTML =
      '<style>:host{display:block;position:relative;min-height:240px}canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}canvas.drag{cursor:grabbing}</style>';
  }
  connectedCallback() {
    if (this.renderer) return;
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.shadowRoot.appendChild(r.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100); this.camera.position.set(0, 0, 6);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x887766, 0.9));
    const sun = new THREE.DirectionalLight(0xffffff, 0.9); sun.position.set(3, 4, 5); this.scene.add(sun);
    this.pivot = new THREE.Group(); this.scene.add(this.pivot);
    this.mx = 0; this.my = 0; this.visible = true; this.clock = new THREE.Clock();
    this._pm = e => {
      const b = this.getBoundingClientRect();
      this.mx = Math.max(-1, Math.min(1, ((e.clientX - b.left) / b.width - 0.5) * 2));
      this.my = Math.max(-1, Math.min(1, ((e.clientY - b.top) / b.height - 0.5) * 2));
    };
    addEventListener('pointermove', this._pm);
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(this);
    this.io = new IntersectionObserver(es => { this.visible = es[0].isIntersecting; }); this.io.observe(this);
    r.setAnimationLoop(() => this.tick());
    this.resize();
    // prioridade: atributo src > CONFIG.modelo > cabeça de exemplo
    const src = this.getAttribute('src') || CONFIG.modelo;
    src ? this.load(src) : this.setModel(createPlaceholderHead());
  }
  disconnectedCallback() {
    if (!this.renderer) return;
    removeEventListener('pointermove', this._pm);
    this.ro.disconnect(); this.io.disconnect();
    if (this.stretchy) this.stretchy.dispose();
    this.stretchy = null;
    this.renderer.setAnimationLoop(null); this.renderer.dispose(); this.renderer.domElement.remove();
    this.renderer = null;
  }
  attributeChangedCallback(n, _, v) {
    if (!this.renderer) return;
    if (n === 'src' && v) this.load(v);
  }
  resize() {
    const w = this.clientWidth || 300, h = this.clientHeight || 300;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
  load(url) {
    return new Promise((ok, bad) => new THREE.GLTFLoader().load(url, ok, undefined, bad))
      .then(g => this.setModel(g.scene))
      .catch(err => { this.dispatchEvent(new CustomEvent('error', { detail: err })); throw err; });
  }
  setModel(obj) {
    if (this.stretchy) { this.stretchy.dispose(); this.pivot.clear(); }
    const box = new THREE.Box3().setFromObject(obj), size = new THREE.Vector3(), ctr = new THREE.Vector3();
    box.getSize(size); box.getCenter(ctr);
    const s = 2 / Math.max(size.x, size.y, size.z);
    obj.scale.multiplyScalar(s); obj.position.sub(ctr.multiplyScalar(s));
    const holder = new THREE.Group(); holder.add(obj); this.pivot.add(holder);
    holder.updateMatrixWorld(true);
    this._f = 0;
    this.stretchy = new StretchyModel(holder, this.camera, this.renderer.domElement, {
      onImpact: e => {
        this.dispatchEvent(new CustomEvent('impact', { detail: e }));
        if (CONFIG.onImpact) CONFIG.onImpact(e);
      }
    });
  }
  // confere se o shader compilou; se não, desliga só a deformação para o modelo continuar visível
  _verify() {
    for (const m of this.stretchy.meshes) {
      const pr = this.renderer.properties.get(m.material).currentProgram;
      if (pr && pr.diagnostics && !pr.diagnostics.runnable) {
        console.error('[stretchy-model] erro no shader, deformação desativada:', pr.diagnostics.programLog);
        m.material.onBeforeCompile = () => {}; m.material.customProgramCacheKey = () => 'simples'; m.material.needsUpdate = true;
      }
    }
  }
  tick() {
    if (!this.visible || !this.stretchy) return;
    const dt = this.clock.getDelta(), p = this.pivot;
    if (!this.stretchy.dragging) {
      // o modelo olha suavemente para o cursor enquanto não está sendo puxado
      p.rotation.y += (this.mx * CONFIG.giroY - p.rotation.y) * 0.06;
      p.rotation.x += (this.my * CONFIG.giroX - p.rotation.x) * 0.06;
    }
    p.updateMatrixWorld(true);
    this.stretchy.update(dt);
    this.renderer.render(this.scene, this.camera);
    if (++this._f === 3) this._verify();
  }
}
if (!customElements.get('stretchy-model')) customElements.define('stretchy-model', StretchyModelElement);

window.StretchyModel = StretchyModel;
window.StretchyConfig = CONFIG;
})();
