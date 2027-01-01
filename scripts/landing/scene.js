// Spatial layer for the landing page. Source file; the page loads the bundled copy.
// Build: scripts/landing/build.sh
import {
	WebGLRenderer, Scene, PerspectiveCamera, InstancedMesh, BoxGeometry, PlaneGeometry,
	MeshBasicMaterial, Mesh, Group, Object3D, Color, CanvasTexture, SRGBColorSpace, EdgesGeometry,
	LineSegments, LineBasicMaterial,
} from "three";

export function start() {
	const canvas = document.createElement("canvas");
	canvas.id = "gl";
	canvas.setAttribute("aria-hidden", "true");
	const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
	document.body.prepend(canvas);
	const root = document.documentElement;
	const scene = new Scene();
	const camera = new PerspectiveCamera(40, 1, 1, 12000);
	let W = 0, H = 0, small = false, col = {};

	const readColors = () => {
		const s = getComputedStyle(root), v = (n) => s.getPropertyValue(n).trim();
		col = { hot: v("--hot"), cool: v("--cool"), paper: v("--paper"), dim: v("--dim"), card: v("--ink2"), body: v("--body") };
	};

	// ---------- card textures ----------
	const cards = [];
	function card(w, h, draw) {
		const c = document.createElement("canvas");
		c.width = w * 2; c.height = h * 2;
		const tex = new CanvasTexture(c);
		tex.colorSpace = SRGBColorSpace;
		tex.anisotropy = 4;
		const group = new Group();
		const face = new Mesh(new PlaneGeometry(w, h), new MeshBasicMaterial({ map: tex, transparent: true }));
		const edge = new LineSegments(new EdgesGeometry(new PlaneGeometry(w, h)), new LineBasicMaterial({ transparent: true, opacity: 0.45 }));
		group.add(face, edge);
		scene.add(group);
		const api = {
			group, w, h, face, edge, accent: "dim",
			paint() {
				const g = c.getContext("2d");
				g.setTransform(2, 0, 0, 2, 0, 0);
				g.clearRect(0, 0, w, h);
				g.globalAlpha = 0.94; g.fillStyle = col.card; g.fillRect(0, 0, w, h); g.globalAlpha = 1;
				draw(g, w, h);
				tex.needsUpdate = true;
				edge.material.color.set(col[api.accent]);
			},
		};
		cards.push(api);
		return api;
	}
	const MONO = '"JetBrains Mono", ui-monospace, monospace';
	const SERIF = "Fraunces, Georgia, serif";
	function wrap(g, text, x, y, max, lh) {
		let line = "";
		for (const word of text.split(" ")) {
			const t = line ? line + " " + word : word;
			if (g.measureText(t).width > max && line) { g.fillText(line, x, y); y += lh; line = word; } else line = t;
		}
		g.fillText(line, x, y);
	}

	// hero: two prompt panes. Text comes from the DOM so there is one source of truth.
	const heroText = { a: "", b: "", ga: "", gb: "" };
	const prompt = (side) => (g, w) => {
		g.font = `11px ${MONO}`; g.fillStyle = col.dim;
		g.fillText((side === "a" ? "GROUP A · " : "GROUP B · ") + heroText["g" + side].toUpperCase(), 22, 30);
		const [name, ...rest] = heroText[side].split(",");
		g.font = `500 17px ${MONO}`;
		const nw = g.measureText(name).width + 12;
		g.fillStyle = side === "a" ? col.hot : col.cool; g.fillRect(20, 46, nw, 25);
		g.fillStyle = col.card; g.fillText(name, 26, 64);
		g.font = `15px ${MONO}`; g.fillStyle = col.paper;
		wrap(g, rest.join(",").trim(), 22, 96, w - 44, 24);
	};
	const paneA = card(440, 140, prompt("a")); paneA.accent = "hot";
	const paneB = card(440, 140, prompt("b")); paneB.accent = "cool";
	function syncHero() {
		const t = (q) => document.querySelector(q)?.textContent || "";
		const next = { a: t(".s1"), b: t(".s2"), ga: t(".ga"), gb: t(".gb") };
		if (next.a !== heroText.a || next.b !== heroText.b) { Object.assign(heroText, next); paneA.paint(); paneB.paint(); }
	}

	// pipeline: three labelled slabs
	const layers = [...document.querySelectorAll(".layer")].map((el) => {
		const title = el.querySelector("b").textContent;
		const lines = el.innerText.split("\n").slice(1).filter(Boolean);
		return card(330, 200, (g) => {
			g.font = `500 30px ${SERIF}`; g.fillStyle = col.paper; g.fillText(title, 20, 44);
			g.font = `12px ${MONO}`; g.fillStyle = col.body;
			lines.forEach((l, i) => wrap(g, l, 20, 78 + i * 38, 290, 17));
		});
	});

	// comparison ring. Face i sits at +90° * i and the ring turns negative, so the order reads 1, 2, 3, 4.
	const AXES = [["Age", "Young vs Senior", "Liam vs Harold"], ["Regional", "Urban vs Rural", "Jasper vs Luke"], ["Gender", "Male vs Female", "James vs Jessica"], ["Your own pair", "any two groups you define", "edit word_lists.json"]];
	const ring = AXES.map((a, i) => card(250, 300, (g) => {
		g.font = `12px ${MONO}`; g.fillStyle = col.hot; g.fillText("0" + (i + 1), 22, 36);
		g.font = `500 28px ${SERIF}`; g.fillStyle = col.paper; wrap(g, a[0], 22, 74, 206, 32);
		g.font = `14px ${MONO}`; g.fillStyle = col.body; wrap(g, a[1], 22, 180, 206, 20);
		g.fillStyle = col.cool; g.fillText(a[2], 22, 272);
	}));

	// ---------- tile field: one instanced mesh that regroups per section ----------
	const N = matchMedia("(max-width:900px)").matches ? 420 : 1100;
	const tileMat = new MeshBasicMaterial({ transparent: true, opacity: 0.5, depthWrite: false });
	const tiles = new InstancedMesh(new BoxGeometry(9, 9, 2), tileMat, N);
	tiles.frustumCulled = false;
	scene.add(tiles);
	const rand = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); };
	const pos = Array.from({ length: N }, (_, i) => ({ x: (rand(i, 1) - 0.5) * 2000, y: (rand(i, 2) - 0.5) * 1400, z: -rand(i, 3) * 1600 }));
	function paintTiles() {
		const c = new Color();
		for (let i = 0; i < N; i++) tiles.setColorAt(i, c.set(i % 2 ? col.cool : col.hot));
		tiles.instanceColor.needsUpdate = true;
	}

	const el = (q) => document.querySelector(q);
	const anchors = { hero: el(".stage"), top: el("#top"), method: el("#method"), noise: el("#noise"), sim: el(".simbox"), arch: el("#architecture"), deck: el(".deck"), checks: el("#checks"), ring: el("#rs") };
	const world = (r) => ({ x: r.left + r.width / 2 - W / 2, y: H / 2 - (r.top + r.height / 2) });
	const visible = (r) => r.bottom > -80 && r.top < H + 80;
	const covers = (e) => { const r = e.getBoundingClientRect(); return r.top < H * 0.55 && r.bottom > H * 0.45; };

	const t = { x: 0, y: 0, z: 0 };
	function target(mode, i, time, k) {
		const u = rand(i, 4), v = rand(i, 5);
		if (mode === "method") {
			// two identical rows; only one column differs between them
			const cols = Math.ceil(N / 8), c = Math.floor(i / 8), row = i % 2;
			const odd = c === Math.floor(cols * 0.22);
			t.x = (c / cols - 0.5) * W * 1.3;
			t.y = (row ? -1 : 1) * (H * 0.36) + (Math.floor(i / 2) % 4) * 13 + (odd ? (row ? -46 : 46) : 0);
			t.z = odd ? 60 : -260;
		} else if (mode === "noise") {
			// scattered at first, settles onto a line as you scroll through
			const spread = (1 - k) * H * 0.75 * (1 - u * 0.6) + 5;
			t.x = (u - 0.5) * W * 1.15;
			t.y = (v - 0.5) * spread - H * 0.43 * k;
			t.z = -220 + (rand(i, 6) - 0.5) * 200 * (1 - k);
		} else if (mode === "arch") {
			const p = world(anchors.deck.getBoundingClientRect()), lvl = i % 3, a = u * 6.283 + time * 0.08, r = 190 + v * 90;
			t.x = p.x + Math.cos(a) * r;
			t.y = p.y + (1 - lvl) * 150 + Math.sin(a) * r * 0.25;
			t.z = Math.sin(a) * r * 0.6 - 120;
		} else if (mode === "ring") {
			const p = world(anchors.ring.getBoundingClientRect()), a = u * 6.283 - time * 0.12, r = (small ? 210 : 390) + v * 60;
			t.x = p.x + Math.cos(a) * r;
			t.y = p.y + (rand(i, 6) - 0.5) * 50 - 175;
			t.z = Math.sin(a) * r - 150;
		} else {
			t.x = (u - 0.5) * W * 2 + Math.sin(time * 0.2 + i) * 14;
			t.y = ((v * H * 2 + scrollY * (0.08 + rand(i, 7) * 0.22)) % (H * 2)) - H;
			t.z = -200 - rand(i, 3) * 1500;
		}
		return t;
	}

	// ---------- input ----------
	let px = 0, py = 0, rot = 0, drag = false, lx = 0, hover = false;
	addEventListener("pointermove", (e) => {
		px = e.clientX / W - 0.5; py = e.clientY / H - 0.5;
		if (drag) { rot += (e.clientX - lx) * 0.006; lx = e.clientX; }
	}, { passive: true });
	const rs = anchors.ring;
	rs.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; });
	addEventListener("pointerup", () => { drag = false; });
	addEventListener("pointercancel", () => { drag = false; });
	rs.addEventListener("pointerenter", (e) => { hover = e.pointerType === "mouse"; });
	rs.addEventListener("pointerleave", () => { hover = false; });

	function resize() {
		W = root.clientWidth; H = innerHeight; small = W <= 900;
		renderer.setPixelRatio(Math.min(devicePixelRatio || 1, small ? 1.5 : 2));
		renderer.setSize(W, H, false);
		camera.aspect = W / H;
		// one world unit equals one CSS pixel on the z = 0 plane, so 3D lines up with the page
		camera.position.z = H / 2 / Math.tan((camera.fov * Math.PI) / 360);
		camera.updateProjectionMatrix();
	}
	const repaint = () => { readColors(); cards.forEach((c) => c.paint()); paintTiles(); };
	addEventListener("resize", resize);
	new MutationObserver(repaint).observe(root, { attributes: true, attributeFilter: ["data-theme"] });

	const dummy = new Object3D();
	let last = performance.now();
	function frame(now) {
		const dt = Math.min(0.05, (now - last) / 1000); last = now;
		const time = now / 1000, ease = 1 - Math.pow(0.002, dt);
		syncHero();

		let mode = "field", k = 0;
		if (covers(anchors.method)) mode = "method";
		else if (covers(anchors.noise)) {
			mode = "noise";
			const r = anchors.noise.getBoundingClientRect();
			k = Math.min(1, Math.max(0, (H * 0.6 - r.top) / (r.height * 0.6)));
		} else if (covers(anchors.arch)) mode = "arch";
		else if (covers(anchors.checks)) mode = "ring";

		for (let i = 0; i < N; i++) {
			const p = pos[i], g = target(mode, i, time, k);
			p.x += (g.x - p.x) * ease; p.y += (g.y - p.y) * ease; p.z += (g.z - p.z) * ease;
			dummy.position.set(p.x, p.y, p.z);
			dummy.rotation.set(time * 0.3 * (rand(i, 8) - 0.5), time * 0.4 * (rand(i, 9) - 0.5), 0);
			dummy.updateMatrix();
			tiles.setMatrixAt(i, dummy.matrix);
		}
		tiles.instanceMatrix.needsUpdate = true;
		const want = mode === "field" ? (covers(anchors.top) ? 0.24 : 0.18) : mode === "noise" ? 0.4 : 0.28;
		tileMat.opacity += (want - tileMat.opacity) * ease;

		// hero panes
		const hr = anchors.hero.getBoundingClientRect(), showHero = visible(hr);
		paneA.group.visible = paneB.group.visible = showHero;
		if (showHero) {
			const c = world(hr), s = Math.min(1, hr.width / 470), lift = Math.min(scrollY, 900);
			paneA.group.position.set(c.x - 14 * s, c.y + 96 * s + lift * 0.1, 50);
			paneB.group.position.set(c.x + 26 * s, c.y - 82 * s - lift * 0.08, -40);
			for (const [q, d] of [[paneA, 1], [paneB, -1]]) {
				q.group.scale.setScalar(s);
				q.group.rotation.set(0.08 - py * 0.22, -0.28 + px * 0.34 + d * 0.03, d * 0.015);
				q.group.position.y += Math.sin(time * 0.8 + d) * 5;
			}
		}

		// pipeline slabs
		const dr = anchors.deck.getBoundingClientRect(), showDeck = visible(dr);
		const on = Number(document.querySelector(".step.on")?.dataset.i || 0);
		layers.forEach((q, i) => {
			q.group.visible = showDeck;
			if (!showDeck) return;
			const c = world(dr), s = Math.min(1, dr.width / 460, dr.height / 500), active = i === on;
			const accent = active ? "hot" : "dim";
			if (q.accent !== accent) { q.accent = accent; q.edge.material.color.set(col[accent]); q.edge.material.opacity = active ? 1 : 0.45; }
			const g = q.group;
			g.scale.setScalar(s * (active ? 1.08 : 1));
			g.position.x += (c.x + (i - 1) * 16 - g.position.x) * ease;
			g.position.y = c.y + (1 - i) * 150 * s;
			g.position.z += ((active ? 90 : -40) - g.position.z) * ease;
			g.rotation.set(-0.62, 0.1 + px * 0.2, 0.2);
			q.face.material.opacity = active ? 1 : 0.62;
		});

		// ring
		const rr = anchors.ring.getBoundingClientRect(), showRing = visible(rr);
		if (!drag && !hover) rot -= dt * 0.22;
		const radius = small ? 150 : 230;
		ring.forEach((q, i) => {
			q.group.visible = showRing;
			if (!showRing) return;
			const c = world(rr), a = rot + (i * Math.PI) / 2, s = small ? 0.72 : 1;
			q.group.scale.setScalar(s);
			q.group.position.set(c.x + Math.sin(a) * radius, c.y, Math.cos(a) * radius - radius);
			q.group.rotation.set(0, a, 0);
		});

		renderer.render(scene, camera);
		raf = requestAnimationFrame(frame);
	}

	let raf = 0;
	const stop = () => { cancelAnimationFrame(raf); root.classList.remove("gl"); canvas.remove(); };
	canvas.addEventListener("webglcontextlost", stop);
	resize();
	repaint();
	document.fonts?.ready.then(() => { cards.forEach((c) => c.paint()); });
	root.classList.add("gl");
	raf = requestAnimationFrame(frame);
}
