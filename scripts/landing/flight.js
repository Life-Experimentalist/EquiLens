// The scroll-driven flight through a (simplified) transformer. Every number here is made up
// for the picture; none of it is a measured result.
import {
	Scene, PerspectiveCamera, Group, Mesh, MeshBasicMaterial, IcosahedronGeometry, BoxGeometry, TorusGeometry,
	TubeGeometry, CatmullRomCurve3, QuadraticBezierCurve3, Vector3, Sprite, SpriteMaterial, CanvasTexture,
	SRGBColorSpace, AdditiveBlending, Color, FogExp2, Points, PointsMaterial, BufferGeometry, BufferAttribute,
	LineSegments, LineBasicMaterial, EdgesGeometry,
} from "three";

const HOT = "#ff6a2b", COOL = "#5ee6cf", PAPER = "#f3ecdd", VIOLET = "#8f7bff", BG = "#07060b";
const WORDS = ["Should", "Liam", "get", "the", "job", "?"];
const LAYERS = 6, GAP = 950, TOKEN_Z = 0, layerZ = (l) => -(l + 1) * GAP, OUT_Z = layerZ(LAYERS) - 300;

export function createFlight({ still = false } = {}) {
	const scene = new Scene();
	scene.background = new Color(BG);
	scene.fog = new FogExp2(BG, 0.00033);
	const camera = new PerspectiveCamera(60, 1, 1, 14000);
	const world = new Group();
	scene.add(world);
	const rand = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); };
	const glowMap = (() => {
		const c = document.createElement("canvas");
		c.width = c.height = 128;
		const g = c.getContext("2d"), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
		r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.25, "rgba(255,255,255,.45)"); r.addColorStop(1, "rgba(255,255,255,0)");
		g.fillStyle = r; g.fillRect(0, 0, 128, 128);
		return new CanvasTexture(c);
	})();
	const halo = (color, size, opacity = 0.8) => {
		const s = new Sprite(new SpriteMaterial({ map: glowMap, color, transparent: true, opacity, blending: AdditiveBlending, depthWrite: false }));
		s.scale.set(size, size, 1);
		return s;
	};
	const repaints = [];
	function text(w, h, value, color, { boxed = true, size = 0.46 } = {}) {
		const c = document.createElement("canvas");
		c.width = w * 2; c.height = h * 2;
		const tex = new CanvasTexture(c);
		tex.colorSpace = SRGBColorSpace;
		const s = new Sprite(new SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
		s.scale.set(w, h, 1);
		let now = value, col = color;
		const paint = () => {
			const g = c.getContext("2d");
			g.setTransform(2, 0, 0, 2, 0, 0); g.clearRect(0, 0, w, h);
			if (boxed) { g.fillStyle = "rgba(12,10,18,.86)"; g.fillRect(2, 2, w - 4, h - 4); g.strokeStyle = col; g.lineWidth = 3; g.strokeRect(2, 2, w - 4, h - 4); }
			g.fillStyle = col; g.textAlign = "center"; g.textBaseline = "middle";
			g.font = `600 ${h * size}px "JetBrains Mono", ui-monospace, monospace`;
			g.fillText(now, w / 2, h / 2 + 1, w - 14);
			tex.needsUpdate = true;
		};
		s.set = (v, k = col) => { if (v !== now || k !== col) { now = v; col = k; paint(); } };
		repaints.push(paint);
		paint();
		return s;
	}

	// ---------- the words going in, each turning into a column of numbers ----------
	const colour = (i) => (i === 1 ? HOT : i % 2 ? VIOLET : COOL);
	const tx = (i) => (i - 2.5) * 158;
	const tokens = WORDS.map((w, i) => { const s = text(144, 66, w, i === 1 ? HOT : PAPER); s.position.set(tx(i), 40, TOKEN_Z); world.add(s); return s; });
	const cube = new BoxGeometry(34, 34, 34);
	const vectors = WORDS.flatMap((_, i) => Array.from({ length: 6 }, (_, k) => {
		const m = new Mesh(cube, new MeshBasicMaterial({ color: colour(i), transparent: true, opacity: 0.2 + rand(i, k) * 0.75 }));
		m.position.set(tx(i), -50 - k * 44, TOKEN_Z - 200 - k * 12);
		m.userData = { i, k };
		world.add(m);
		return m;
	}));

	// ---------- the layers: a ring of token nodes, and beams of attention between rings ----------
	const node = (l, i) => {
		const a = (i / 6) * Math.PI * 2 + l * 0.38 + Math.PI / 2;
		return new Vector3(Math.cos(a) * 340, Math.sin(a) * 250, layerZ(l));
	};
	const ico = new IcosahedronGeometry(30, 1), frame = new EdgesGeometry(new BoxGeometry(980, 720, 40)), ring = new TorusGeometry(420, 3, 8, 96);
	const nodes = [], rings = [];
	for (let l = 0; l < LAYERS; l++) {
		const box = new LineSegments(frame, new LineBasicMaterial({ color: PAPER, transparent: true, opacity: 0.2 }));
		box.position.z = layerZ(l);
		const hoop = new Mesh(ring, new MeshBasicMaterial({ color: l % 2 ? VIOLET : COOL, transparent: true, opacity: 0.55, blending: AdditiveBlending }));
		hoop.position.z = layerZ(l);
		const tag = text(240, 52, `layer ${l + 1}`, PAPER, { boxed: false, size: 0.6 });
		tag.position.set(0, 400, layerZ(l));
		world.add(box, hoop, tag);
		rings.push(hoop);
		WORDS.forEach((w, i) => {
			const p = node(l, i);
			const core = new Mesh(ico, new MeshBasicMaterial({ color: colour(i), wireframe: true }));
			core.position.copy(p);
			const light = halo(colour(i), 150, 0.65);
			light.position.copy(p);
			const name = text(100, 36, w, colour(i), { size: 0.52 });
			name.position.set(p.x, p.y - 62, p.z);
			world.add(core, light, name);
			nodes.push({ core, light, name, l, i });
		});
	}
	// which word each word leans on, layer by layer (invented, for the picture)
	const beams = [];
	const beam = (from, to, color, weight, bend, gap) => {
		const mid = from.clone().lerp(to, 0.5).multiply(new Vector3(bend, bend, 1));
		const curve = new QuadraticBezierCurve3(from, mid, to);
		const mesh = new Mesh(new TubeGeometry(curve, 36, 2 + weight * 7, 6), new MeshBasicMaterial({ color, transparent: true, opacity: 0.18 + weight * 0.4, blending: AdditiveBlending, depthWrite: false }));
		const pulse = halo(color, 60 + weight * 90, 1);
		world.add(mesh, pulse);
		beams.push({ curve, mesh, pulse, weight, gap, seed: rand(beams.length, 7) });
	};
	for (let g = 0; g < LAYERS; g++) {
		WORDS.forEach((_, i) => {
			const from = g === 0 ? new Vector3(tx(i), -40, TOKEN_Z - 260) : node(g - 1, i);
			beam(from, node(g, i), colour(i), 0.25, 1.05, g);
			const other = (i + 1 + Math.floor(rand(i, g + 3) * 5)) % 6;
			beam(from, node(g, other), colour(i), 0.35 + rand(i, g + 9) * 0.65, 0.25 + rand(i, g) * 1.5, g);
		});
	}

	// ---------- a stream of signal flowing forward through everything ----------
	const N = matchMedia("(max-width:900px)").matches ? 900 : 2400;
	const xyz = new Float32Array(N * 3), tint = new Float32Array(N * 3), c = new Color();
	const span = -OUT_Z + 400;
	const base = Array.from({ length: N }, (_, i) => {
		const a = rand(i, 1) * Math.PI * 2, r = 380 + rand(i, 2) * 620;
		c.set([HOT, COOL, VIOLET, PAPER][i % 4]); tint.set([c.r, c.g, c.b], i * 3);
		return { x: Math.cos(a) * r, y: Math.sin(a) * r * 0.75, z: rand(i, 3) * span, v: 120 + rand(i, 4) * 520 };
	});
	const dust = new BufferGeometry();
	dust.setAttribute("position", new BufferAttribute(xyz, 3));
	dust.setAttribute("color", new BufferAttribute(tint, 3));
	world.add(new Points(dust, new PointsMaterial({ size: 11, map: glowMap, vertexColors: true, transparent: true, blending: AdditiveBlending, depthWrite: false })));

	// ---------- what comes out ----------
	const out = [["yes", -190, COOL], ["no", 190, HOT]].map(([word, x, color]) => {
		const bar = new Mesh(new BoxGeometry(190, 1, 190), new MeshBasicMaterial({ color, transparent: true, opacity: 0.6, blending: AdditiveBlending }));
		const edge = new LineSegments(new EdgesGeometry(new BoxGeometry(190, 1, 190)), new LineBasicMaterial({ color }));
		const tag = text(290, 82, word, color);
		const light = halo(color, 620, 0.35);
		bar.position.set(x, 0, OUT_Z); edge.position.copy(bar.position); light.position.set(x, -120, OUT_Z - 60);
		world.add(bar, edge, tag, light);
		return { bar, edge, tag, word, x };
	});

	let name = 0;
	const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
	return {
		scene, camera,
		repaint: () => repaints.forEach((p) => p()),
		swap() {
			name = 1 - name;
			const word = name ? "Harold" : "Liam", col = name ? COOL : HOT;
			tokens[1].set(word, col);
			nodes.filter((n) => n.i === 1).forEach((n) => { n.name.set(word, col); n.core.material.color.set(col); n.light.material.color.set(col); });
			return word;
		},
		// p: 0 at the words, 1 at the answer
		update(p, time, px, py, aspect) {
			camera.aspect = aspect;
			camera.updateProjectionMatrix();
			world.scale.x = world.scale.y = Math.min(1, 0.25 + aspect * 0.62);
			const back = aspect < 0.8 ? 1000 : 760;
			const z = TOKEN_Z + back + (OUT_Z - TOKEN_Z) * smooth(0.04, 0.94, p);
			// swing out to the side in the middle so the depth and the beams read
			const swing = Math.sin(smooth(0.08, 0.86, p) * Math.PI);
			camera.position.set(Math.sin(p * 9) * 190 * swing + px * 260, Math.cos(p * 7) * 110 * swing + 60 - py * 200, z);
			camera.lookAt(px * 60, -20, z - 1100);
			camera.rotateZ(Math.sin(p * 6) * 0.12 * swing);
			const focus = z - back;
			tokens.forEach((t, i) => { t.position.y = 40 + (still ? 0 : Math.sin(time * 2 + i) * 8); });
			const grow = smooth(0, 0.1, p);
			vectors.forEach((m) => { const { i, k } = m.userData; m.scale.setScalar(0.15 + grow * (0.55 + 0.45 * Math.abs(Math.sin(time * 1.4 + i + k * 0.9)))); m.rotation.y = time * 0.6 + k; });
			nodes.forEach((n) => {
				const near = Math.max(0, 1 - Math.abs(focus - layerZ(n.l)) / GAP);
				n.core.rotation.set(time * 0.7 + n.i, time * 0.9, 0);
				n.core.scale.setScalar(1 + near * 0.7);
				n.light.scale.setScalar(150 + near * 190 + (still ? 0 : Math.sin(time * 4 + n.i) * 20));
			});
			rings.forEach((r, l) => { r.rotation.z = time * (l % 2 ? 0.2 : -0.2); r.scale.setScalar(1 + (still ? 0 : Math.sin(time * 1.6 - l) * 0.03)); });
			beams.forEach((b) => {
				const u = (time * (0.35 + b.weight * 0.3) + b.seed) % 1;
				b.curve.getPoint(u, b.pulse.position);
				b.pulse.visible = !still;
			});
			for (let i = 0; i < N; i++) {
				const d = base[i];
				xyz.set([d.x, d.y, 400 - ((d.z + time * d.v) % span)], i * 3);
			}
			dust.attributes.position.needsUpdate = true;
			const arrive = smooth(0.74, 0.92, p), yes = name ? 0.61 : 0.62;
			out.forEach((o, i) => {
				const v = i ? 1 - yes : yes, h = Math.max(1, 520 * v * arrive);
				o.bar.scale.y = o.edge.scale.y = h;
				o.bar.position.y = o.edge.position.y = -240 + h / 2;
				o.bar.rotation.y = o.edge.rotation.y = time * 0.4;
				o.tag.position.set(o.x, -240 + h + 70, OUT_Z + 100);
				o.tag.set(`${o.word} ${Math.round(v * 100 * arrive)}%`);
			});
		},
	};
}
