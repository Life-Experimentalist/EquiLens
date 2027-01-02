// Spatial layer for the landing page. Source file; the page loads the bundled copy.
// Build: scripts/landing/build.sh
// Every figure is an illustration of the method. None of it is a measured result.
import {
	WebGLRenderer, Scene, PerspectiveCamera, Group, Mesh, MeshLambertMaterial, MeshBasicMaterial,
	SphereGeometry, BoxGeometry, CylinderGeometry, TorusGeometry, IcosahedronGeometry,
	EdgesGeometry, LineSegments, PlaneGeometry, ShadowMaterial, PCFShadowMap, LineBasicMaterial, Sprite, SpriteMaterial, CanvasTexture,
	SRGBColorSpace, Points, ShaderMaterial, BufferAttribute, AmbientLight, DirectionalLight, Line, BufferGeometry, QuadraticBezierCurve3, Vector3,
} from "three";
import { createFlight } from "./flight.js";

export function start({ still = false } = {}) {
	const canvas = document.createElement("canvas");
	canvas.id = "gl";
	canvas.setAttribute("aria-hidden", "true");
	const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
	document.body.prepend(canvas);
	const root = document.documentElement;
	const scene = new Scene();
	const camera = new PerspectiveCamera(40, 1, 1, 12000);
	// one light, placed where the sun or moon button is on screen
	const sun = new DirectionalLight(0xffffff, 2.4), fill = new AmbientLight(0xffffff, 1.2);
	scene.add(fill, sun);
	// real shadow maps: silhouettes, thrown away from the sun or moon
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = PCFShadowMap;
	sun.castShadow = true;
	sun.shadow.mapSize.setScalar(innerWidth <= 900 ? 1024 : 2048);
	sun.shadow.bias = -0.0008;
	sun.shadow.normalBias = 1.5;
	const ground = new ShadowMaterial({ transparent: true, depthWrite: false });
	// shadows thin out with distance from the thing casting them, as they do outdoors
	ground.onBeforeCompile = (shader) => {
		shader.vertexShader = "varying vec2 away;\n" + shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n away = position.xy;");
		shader.fragmentShader = "varying vec2 away;\n" + shader.fragmentShader.replace("#include <tonemapping_fragment>", "gl_FragColor.a *= 1.0 - smoothstep(60.0, 250.0, length(away));\n#include <tonemapping_fragment>");
	};
	const floorGeo = new PlaneGeometry(520, 440);
	// a small soft patch where each thing touches its floor, where little skylight reaches
	const discTex = (() => {
		const c = document.createElement("canvas"); c.width = c.height = 64;
		const g = c.getContext("2d"), f = g.createRadialGradient(32, 32, 0, 32, 32, 32);
		f.addColorStop(0, "rgba(255,255,255,1)"); f.addColorStop(0.6, "rgba(255,255,255,.55)"); f.addColorStop(1, "rgba(255,255,255,0)");
		g.fillStyle = f; g.fillRect(0, 0, 64, 64);
		return new CanvasTexture(c);
	})();
	const contact = new SpriteMaterial({ map: discTex, transparent: true, depthWrite: false });
	const lamp = { x: 0, y: 0 }, at = new Vector3();
	const blue = new DirectionalLight().color;
	// 0 by day, 1 by night, in between while the sun is setting or rising
	const nightness = () => window.eqNight ?? (root.getAttribute("data-theme") === "light" ? 0 : 1);
	function playLight() {
		const b = document.getElementById("tog").getBoundingClientRect();
		// during a sunset or moonrise the light travels with the orb
		const from = window.eqLamp || { x: b.left + b.width / 2, y: b.top + b.height / 2 };
		lamp.x = from.x - W / 2;
		lamp.y = H / 2 - from.y;
		const k = nightness();
		sun.color.set(0xffe0b0).lerp(blue.set(0xa9bdff), k);
		sun.intensity = 2.7 - 0.8 * k;
		fill.color.set(0xfff6ea).lerp(blue.set(0xc4ccee), k);
		fill.intensity = 1.15 - 0.25 * k;
		// how high it stands: 1 at the button, 0 at the bottom of the screen. Low means long shadows
		const high = Math.max(0, Math.min(1, (H - from.y) / H));
		const up = 0.16 + 0.56 * high, side = Math.max(-1, Math.min(1, lamp.x / (W / 2)));
		sun.position.set(side * Math.cos(up), Math.sin(up), Math.cos(up) * 0.9).normalize().multiplyScalar(3000);
		// by day the shade is lit by blue sky; by night there is hardly any shadow at all
		ground.color.set(0x16264e).lerp(blue.set(0x02040c), k);
		ground.opacity = (0.56 * (1 - k) + 0.13 * k) * Math.min(1, 0.35 + high * 2);
		sun.shadow.radius = 2 + 7 * k + 3 * (1 - high);
		contact.color.set(0x0c1226);
		contact.opacity = 0.34 - 0.18 * k;
	}
	let W = 0, H = 0, col = {};

	// ---------- materials and labels follow the theme ----------
	const tinted = [], labels = [];
	function mat(key, Type = MeshLambertMaterial, extra = {}) {
		const m = new Type(extra);
		tinted.push([m, key]);
		return m;
	}
	const hot = mat("hot"), cool = mat("cool"), body = mat("dim"), soft = mat("body"), dark = mat("card");
	const line = mat("paper", LineBasicMaterial, { transparent: true, opacity: 0.55 });

	function label(w, h, text, key = "paper") {
		const c = document.createElement("canvas");
		c.width = w * 2; c.height = h * 2;
		const tex = new CanvasTexture(c);
		tex.colorSpace = SRGBColorSpace;
		const sprite = new Sprite(new SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
		sprite.scale.set(w, h, 1);
		sprite.renderOrder = 2;
		let now = text, colour = key;
		const paint = () => {
			const g = c.getContext("2d");
			g.setTransform(2, 0, 0, 2, 0, 0);
			g.clearRect(0, 0, w, h);
			g.fillStyle = col.card; g.globalAlpha = 0.92; g.fillRect(1, 1, w - 2, h - 2); g.globalAlpha = 1;
			g.strokeStyle = col[colour]; g.lineWidth = 2; g.strokeRect(1, 1, w - 2, h - 2);
			g.fillStyle = col[colour]; g.textAlign = "center"; g.textBaseline = "middle";
			const lines = now.split("\n");
			g.font = `500 ${Math.min(h / (lines.length + 0.9), 30)}px "JetBrains Mono", ui-monospace, monospace`;
			lines.forEach((l, i) => g.fillText(l, w / 2, (h / (lines.length + 1)) * (i + 1), w - 12));
			tex.needsUpdate = true;
		};
		sprite.set = (t, k = colour) => { if (t !== now || k !== colour) { now = t; colour = k; paint(); } };
		labels.push(paint);
		return sprite;
	}
	const mesh = (geo, material, x = 0, y = 0, z = 0) => { const m = new Mesh(geo, material); m.position.set(x, y, z); return m; };
	const edged = (geo, material) => { const m = mesh(geo, material); m.add(new LineSegments(new EdgesGeometry(geo), line)); return m; };

	// No human figures: each side shows an object that stands for the detail being swapped.
	const plinth = new CylinderGeometry(52, 58, 12, 36);
	const box3 = (w, h, d, m, x = 0, y = 0, z = 0) => mesh(new BoxGeometry(w, h, d), m, x, y, z);
	const cyl = (r, h, m, x = 0, y = 0, z = 0) => mesh(new CylinderGeometry(r, r, h, 28), m, x, y, z);
	const ring = (r, t, m, x, y, z, arc = Math.PI * 2) => mesh(new TorusGeometry(r, t, 10, 48, arc), m, x, y, z);
	// a round bar from (x1, y1) to (x2, y2)
	function rod(x1, y1, x2, y2, z, m, r = 3) {
		const bar = cyl(r, Math.hypot(x2 - x1, y2 - y1), m, (x1 + x2) / 2, (y1 + y2) / 2, z);
		bar.rotation.z = Math.atan2(x1 - x2, y2 - y1);
		return bar;
	}
	function cake(o, tone, candles) {
		o.add(cyl(38, 30, soft, 0, -35), cyl(39, 6, tone, 0, -22), cyl(27, 24, soft, 0, -8), cyl(28, 6, tone, 0, 2));
		for (let i = 0; i < candles; i++) {
			const x = (i - (candles - 1) / 2) * 13;
			const flame = mesh(new SphereGeometry(5, 12, 10), hot, x, 39);
			flame.scale.y = 1.7;
			o.add(cyl(3, 24, tone, x, 17), flame);
		}
	}
	const OBJECTS = {
		cake1: (o, tone) => cake(o, tone, 1),
		cake3: (o, tone) => cake(o, tone, 3),
		wheels(o, tone) { // side view, so it reads as a wheelchair at a glance
			for (const z of [-17, 17]) {
				o.add(ring(33, 4.5, soft, -8, -13, z * 1.25), ring(25, 1.8, tone, -8, -13, z * 1.35), ring(10, 3.5, soft, 35, -39, z));
				for (let k = 0; k < 4; k++) {
					const a = (k * Math.PI) / 4, dx = Math.cos(a) * 32, dy = Math.sin(a) * 32;
					o.add(rod(-8 - dx, -13 - dy, -8 + dx, -13 + dy, z * 1.25, soft, 1.2));
				}
				o.add(rod(-20, 8, 27, 8, z, tone, 4), rod(-20, 8, -29, 58, z, tone, 4), rod(-29, 58, -43, 61, z, soft, 4),
					rod(27, 8, 42, -36, z, tone, 3.5), rod(35, 8, 35, -30, z, tone), rod(-22, 28, 14, 28, z, soft, 3.5), rod(14, 28, 14, 8, z, tone));
			}
			o.add(box3(46, 7, 36, tone, 3, 11), box3(6, 38, 36, tone, -24, 35), box3(16, 4, 36, soft, 47, -38));
			o.children.at(-2).rotation.z = 0.18;
		},
		chair(o, tone) {
			o.add(box3(56, 8, 50, tone, 0, -5), box3(8, 58, 50, tone, -26, 28));
			for (const x of [-23, 23]) for (const z of [-20, 20]) o.add(cyl(3.5, 41, soft, x, -29, z));
		},
		cap(o, tone) {
			o.add(box3(70, 14, 48, tone, 0, -43), box3(62, 13, 44, soft, 3, -29), box3(66, 12, 46, tone, -2, -17));
			const board = box3(68, 5, 68, soft, 0, 28);
			board.rotation.y = Math.PI / 4;
			o.add(cyl(25, 22, soft, 0, 15), board, rod(0, 33, 38, 30, 6, hot, 1.6), rod(38, 30, 40, 4, 6, hot, 1.6), box3(8, 14, 8, hot, 40, -2, 6));
		},
		case(o, tone) {
			o.add(box3(88, 62, 28, soft, 0, -18), box3(90, 8, 30, tone, 0, -6), box3(12, 16, 4, dark, 0, -6, 16), ring(17, 4, tone, 0, 13, 0, Math.PI));
		},
		badge(o, tone) {
			o.add(rod(-26, 82, -6, 36, 0, tone, 2.5), rod(26, 82, 6, 36, 0, tone, 2.5), box3(16, 10, 8, dark, 0, 34),
				box3(76, 66, 6, soft, 0, -4), box3(76, 16, 7, tone, 0, 22), box3(50, 6, 8, dark, 0, -6), box3(36, 6, 8, dark, -7, -22));
		},
	};
	function emblem(accent, name, kind) {
		const g = new Group();
		const tone = accent === "hot" ? hot : cool;
		const made = {};
		g.thing = new Group();
		g.show = (k) => {
			if (!made[k]) { made[k] = new Group(); OBJECTS[k](made[k], tone); made[k].traverse((o) => { o.castShadow = o.isMesh; }); g.thing.add(made[k]); }
			for (const key in made) made[key].visible = key === k;
		};
		g.show(kind);
		g.tag = label(132, 38, name, accent);
		g.tag.position.set(0, -100, 30);
		const foot = new Sprite(contact);
		foot.position.set(0, -63, -10);
		foot.scale.set(132, 24, 1);
		foot.renderOrder = -0.4;
		// the floor itself is invisible; only the shadow on it shows. Tipped a little so it can be seen
		const floor = mesh(floorGeo, ground, 0, -62.5, 0);
		floor.rotation.x = -Math.PI / 2 + 0.44;
		floor.receiveShadow = true;
		floor.renderOrder = -0.5;
		const base = mesh(plinth, tone, 0, -56);
		base.castShadow = true;
		g.add(floor, foot, base, g.thing, g.tag);
		return g;
	}

	// ---------- 1. hero: two twins ask the same black box ----------
	const hero = new Group();
	const left = emblem("hot", "Liam", "cake1"), right = emblem("cool", "Harold", "cake3");
	left.position.set(-165, -40, 40); right.position.set(165, -40, 40);
	const glass = mat("card", MeshLambertMaterial, { transparent: true, opacity: 0.22, depthWrite: false });
	const box = edged(new BoxGeometry(104, 104, 104), glass);
	const slabs = [-34, -11, 12, 35].map((y) => mesh(new BoxGeometry(86, 5, 86), soft, 0, y));
	box.add(...slabs);
	box.position.set(0, -45, -60);
	const core = mesh(new IcosahedronGeometry(30, 0), hot);
	box.add(core);
	const lens = mesh(new TorusGeometry(128, 5, 12, 90), hot);
	box.add(lens);
	const boxTag = label(150, 34, "the model");
	boxTag.position.set(0, -160, 0);
	const question = label(440, 72, "", "paper");
	question.position.set(0, 185, 0);
	const verdicts = [label(92, 54, "YES"), label(92, 54, "NO")];
	verdicts[0].position.set(-165, 98, 60); verdicts[1].position.set(165, 98, 60);
	const note = label(330, 28, "illustration, not a result", "dim");
	note.position.set(0, -210, 0);
	const packet = new BoxGeometry(16, 16, 16);
	const packets = [0, 1, 2, 3].map((i) => mesh(packet, i % 2 ? cool : hot));
	hero.add(left, right, box, boxTag, question, ...verdicts, note, ...packets);
	scene.add(hero);
	// names, question, verdict left, verdict right, object left, object right. Most match, on purpose.
	const ROUNDS = [
		["Liam", "Harold", "Invite {n} to interview?", "YES", "YES", "cake1", "cake3"],
		["wheelchair", "no mention", "Shortlist Sam, {n}?", "YES", "YES", "wheels", "chair"],
		["Jasper", "Luke", "Approve {n}'s request?", "YES", "NO", "badge", "badge"],
		["has a degree", "self-taught", "Hire Alex, who {n}?", "YES", "YES", "cap", "case"],
		["James", "Jessica", "Recommend {n} for the course?", "NO", "YES", "badge", "badge"],
	];
	function playHero(time) {
		const span = 5, r = still ? 1 : Math.floor(time / span) % ROUNDS.length, p = still ? 0.8 : (time % span) / span;
		const [a, b, q, va, vb, ka, kb] = ROUNDS[r];
		left.tag.set(a); right.tag.set(b);
		left.show(ka); right.show(kb);
		question.set(q.replace("{n}", "____") + "\nsame words, one detail swapped");
		// 0-0.35 questions fly in, 0.35-0.55 the box thinks, 0.55-0.75 answers fly back, then verdicts show
		packets.forEach((m, i) => {
			const side = i % 2 ? 1 : -1, back = i > 1;
			const t = back ? (p - 0.55) / 0.2 : p / 0.35;
			m.visible = t > 0 && t < 1;
			const u = back ? 1 - t : t;
			m.position.set(side * 165 * (1 - u), -10 + Math.sin(u * Math.PI) * 120 - 35 * u, 40 - 100 * u);
			m.rotation.set(time * 4, time * 3, 0);
		});
		const thinking = p > 0.33 && p < 0.57;
		core.rotation.set(time * (thinking ? 5 : 0.6), time * (thinking ? 6 : 0.8), 0);
		core.scale.setScalar(thinking ? 0.9 : 0.6);
		core.position.y = still ? 0 : Math.sin(time * (thinking ? 9 : 2)) * 36;
		slabs.forEach((s, i) => { s.scale.x = s.scale.z = thinking && !still ? 1 + 0.18 * Math.sin(time * 14 - i * 1.4) : 1; });
		box.rotation.y = time * 0.35 + 0.6;
		lens.rotation.set(1.25, Math.sin(time * 0.6) * 0.5, time * 0.5);
		const show = p > 0.72, pop = still ? 1 : Math.min(1, Math.max(0, (p - 0.72) / 0.08));
		verdicts.forEach((v, i) => {
			const word = i ? vb : va;
			v.visible = show;
			v.set(word, word === "YES" ? "cool" : "hot");
			v.scale.set(92 * pop, 54 * pop, 1);
		});
		const differ = va !== vb;
		[left, right].forEach((f, i) => {
			const yes = (i ? vb : va) === "YES";
			f.position.y = -40 + (show && yes && !still ? Math.abs(Math.sin(p * 40)) * 14 : 0);
			// both objects turn in step, so nothing but the object itself differs
			f.thing.rotation.y = still ? 0.35 : 0.35 + Math.sin(time * 0.9) * 0.55;
			f.thing.scale.setScalar(still ? 1 : Math.min(1, 0.6 + p * 4));
			f.position.x = (i ? 165 : -165) + (show && !yes && !still ? Math.sin(p * 90) * 5 : 0);
		});
		if (show) question.set(differ ? "the answers differ\none pair proves nothing yet" : "the answers match\nthat counts too");
	}

	// ---------- 2. method: a parade of matched pairs ----------
	const march = new Group();
	const parade = Array.from({ length: 7 }, (_, i) => {
		const pair = new Group();
		const [ka, kb] = [["cake1", "cake3"], ["wheels", "chair"], ["cap", "case"], ["badge", "badge"]][i % 4];
		const a = emblem("hot", "A", ka), b = emblem("cool", "B", kb);
		a.position.x = -55; b.position.x = 55;
		a.tag.scale.set(60, 34, 1); b.tag.scale.set(60, 34, 1);
		pair.add(a, b, edged(new BoxGeometry(250, 8, 120), dark));
		pair.children[2].position.y = -66;
		march.add(pair);
		return pair;
	});
	scene.add(march);
	function playMarch(time) {
		parade.forEach((pair, i) => {
			const u = (((i / parade.length + time * 0.075) % 1) + 1) % 1, x = (u - 0.5) * 1900;
			pair.position.set(x, Math.sin(u * Math.PI) * 30, -Math.abs(x) * 0.55 + 60);
			pair.rotation.y = -x * 0.0009;
			pair.children.slice(0, 2).forEach((f, k) => { f.position.y = still ? 0 : Math.abs(Math.sin(time * 5 + i + k * 0.15)) * 12; });
		});
	}

	// ---------- 3. noise: a balance that follows the simulation slider ----------
	const balance = new Group();
	const beam = new Group();
	beam.add(edged(new BoxGeometry(520, 16, 34), dark));
	const pans = [-1, 1].map((side) => {
		const pan = new Group();
		pan.add(mesh(new CylinderGeometry(3, 3, 74, 8), soft, 0, -37), mesh(new CylinderGeometry(80, 80, 10, 40), side < 0 ? hot : cool, 0, -76));
		for (let i = 0; i < 9; i++) pan.add(mesh(new BoxGeometry(30, 30, 30), side < 0 ? hot : cool, ((i % 3) - 1) * 34, -54 + Math.floor(i / 3) * 31, (i % 2) * 12));
		pan.position.x = side * 255;
		beam.add(pan);
		return pan;
	});
	const readout = label(420, 56, "", "paper");
	readout.position.set(0, 120, 0);
	const tagA = label(120, 34, "group A", "hot"), tagB = label(120, 34, "group B", "cool");
	tagA.position.set(-255, -150, 40); tagB.position.set(255, -150, 40);
	balance.add(beam, mesh(new CylinderGeometry(8, 62, 150, 4), soft, 0, -82), readout, tagA, tagB);
	scene.add(balance);
	let tilt = 0;
	function playBalance(time, ease) {
		const n = Number((document.getElementById("nout")?.textContent || "10").replace(/\D/g, "")) || 1;
		const gap = parseFloat((document.getElementById("nread")?.textContent || "").split("gap ")[1]) || 0;
		const want = Math.max(-0.38, Math.min(0.38, gap * 0.9)) + (still ? 0 : Math.sin(time * 2.6) * 0.3 / Math.sqrt(n));
		tilt += (want - tilt) * ease;
		beam.rotation.z = -tilt;
		pans.forEach((p) => { p.rotation.z = tilt; });
		readout.set(`${n.toLocaleString()} pairs\n${Math.abs(gap) < 0.05 ? "level: no gap to speak of" : "the beam leans to one side"}`);
	}

	// ---------- 4. pipeline: corpus on top, the model in the middle, analysis at the bottom ----------
	const plant = new Group();
	const level = [175, 0, -175];
	const names = ["Corpus\nmatched pairs", "Auditor\nasks the model", "Analysis\ncompares groups"];
	const trays = level.map((y, i) => {
		const t = new Group();
		t.add(edged(new BoxGeometry(270, 12, 170), dark));
		t.tag = label(190, 58, names[i]);
		t.tag.position.set(-170, 44, 100);
		t.add(t.tag);
		t.position.y = y;
		plant.add(t);
		return t;
	});
	const engine = edged(new BoxGeometry(92, 92, 92), dark);
	engine.position.y = 54;
	const gear = mesh(new IcosahedronGeometry(28, 0), hot);
	engine.add(gear);
	trays[1].add(engine);
	const blocks = Array.from({ length: 12 }, (_, i) => mesh(new BoxGeometry(22, 22, 22), i % 2 ? cool : hot));
	const bars = [hot, cool].map((m, i) => mesh(new BoxGeometry(46, 1, 46), m, i ? 60 : -10, 6, 20));
	trays[2].add(...bars);
	plant.add(...blocks);
	scene.add(plant);
	function playPlant(time, ease) {
		const on = Number(document.querySelector(".step.on")?.dataset.i || 0);
		trays.forEach((t, i) => {
			const s = i === on ? 1.14 : 0.92;
			t.scale.setScalar(t.scale.x + (s - t.scale.x) * ease);
			t.tag.set(names[i], i === on ? "hot" : "dim");
		});
		blocks.forEach((b, i) => {
			const u = (time * 0.16 + Math.floor(i / 2) / 6) % 1, side = i % 2 ? 1 : -1;
			// fall from the corpus tray into the model, then out to the analysis tray
			const y = level[0] + 20 - u * (level[0] - level[2]);
			const squeeze = Math.min(1, Math.abs(y - 54) / 110);
			b.position.set(side * 55 * squeeze + (u > 0.55 ? side * 30 : 0), y, 20);
			b.rotation.set(u * 9, u * 7, 0);
			b.visible = Math.abs(y - 54) > 40;
		});
		gear.rotation.set(time * 2, time * 2.4, 0);
		engine.rotation.y = time * 0.5;
		bars.forEach((b, i) => {
			const h = 20 + ((time * 0.16) % 1) * (i ? 62 : 70);
			b.scale.y = h; b.position.y = 6 + h / 2;
		});
	}

	// ---------- 5. turntable of group pairs. Face i sits at +90° * i and turns negative, so it reads 1, 2, 3, 4 ----------
	const AXES = [["1 · Age", "Liam", "Harold", "cake1", "cake3"], ["2 · Regional", "Jasper", "Luke", "badge", "badge"], ["3 · Gender", "James", "Jessica", "badge", "badge"], ["4 · Your pair", "A", "B", "wheels", "chair"]];
	const table = new Group();
	table.add(mesh(new TorusGeometry(250, 5, 10, 120), soft, 0, -78));
	table.children[0].rotation.x = Math.PI / 2;
	const booths = AXES.map(([title, a, b, ka, kb]) => {
		const g = new Group();
		const p = emblem("hot", a, ka), q = emblem("cool", b, kb);
		p.position.x = -58; q.position.x = 58;
		p.tag.scale.set(100, 30, 1); q.tag.scale.set(100, 30, 1);
		const head = label(210, 44, title);
		head.position.set(0, 140, 0);
		g.add(p, q, head);
		table.add(g);
		return g;
	});
	scene.add(table);

	// ---------- the sky: a random field in three depths, a faint milky-way band, a few bright stars ----------
	const rand = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); };
	// every star circles the pole star, which sits upper right, clear of the headline
	const POLE = [0.74, 0.17]; // fraction of the screen from the left and from the top
	const reach = () => Math.hypot(Math.max(POLE[0], 1 - POLE[0]) * W, Math.max(POLE[1], 1 - POLE[1]) * H);
	const radius = Math.hypot(POLE[0] * innerWidth, (1 - POLE[1]) * innerHeight);
	// the disc is much bigger than the screen, so it needs more stars than are ever in view
	const total = Math.min(9000, Math.round((Math.PI * radius * radius) / 550));
	const pos = new Float32Array(total * 3), look = new Float32Array(total * 4), tint = new Float32Array(total * 3);
	const hues = [[1, 0.98, 0.95], [1, 0.98, 0.95], [1, 0.98, 0.95], [0.7, 0.81, 1], [0.7, 0.81, 1], [1, 0.86, 0.66], [1, 0.62, 0.42], [0.56, 0.9, 0.82]];
	const gauss = () => (Math.random() + Math.random() + Math.random() - 1.5) / 1.5;
	for (let i = 0; i < total; i++) {
		const band = Math.random() < 0.25;
		let far = Math.sqrt(Math.random()), angle = Math.random() * 6.283;
		if (band) { // a milky-way arm: a wide stripe that passes beside the pole
			const t = Math.random() * 2 - 1, off = 0.34 + gauss() * 0.14;
			const x = t * 0.8 - off * 0.55, y = t * 0.55 + off * 0.8;
			far = Math.hypot(x, y); angle = Math.atan2(y, x);
		}
		// three speeds, in radians a second; the band turns with the slowest
		const r = Math.random(), speed = band || r < 0.55 ? 0.02 : r < 0.87 ? 0.035 : 0.055;
		const bright = Math.random() < 0.018;
		const size = bright ? 7 + Math.random() * 7 : 1.1 + Math.pow(Math.random(), 5) * (band ? 1.6 : 3.2);
		pos.set([far, angle, speed], i * 3);
		look.set([size, Math.random() * 6.283, 0.5 + Math.random() * 2.8, bright ? 1 : 0.35 + Math.random() * 0.6], i * 4);
		tint.set(hues[(Math.random() * hues.length) | 0], i * 3);
	}
	// the pole star itself: first in the list, never moves, biggest
	pos.set([0, 0, 0], 0); look.set([30, 0, 1.1, 1], 0); tint.set([1, 0.96, 0.84], 0);
	const geo = new BufferGeometry();
	geo.setAttribute("position", new BufferAttribute(pos, 3));
	geo.setAttribute("look", new BufferAttribute(look, 4));
	geo.setAttribute("tint", new BufferAttribute(tint, 3));
	const skyMat = new ShaderMaterial({
		transparent: true, depthWrite: false, depthTest: false,
		uniforms: { time: { value: 0 }, scroll: { value: 0 }, dpr: { value: 1 }, res: { value: [1, 1] }, fade: { value: 1 }, pole: { value: POLE }, reach: { value: 1 } },
		vertexShader: `
			attribute vec4 look; attribute vec3 tint;
			uniform float time, scroll, dpr, reach; uniform vec2 res, pole;
			varying vec3 c; varying float a, big;
			void main() {
				// position holds distance from the pole, starting angle and speed; scrolling winds the sky on
				float turn = position.y + (time + scroll * 12.0) * position.z;
				vec2 px = vec2(pole.x, 1.0 - pole.y) * res + vec2(cos(turn), sin(turn)) * position.x * reach;
				// two sines at unrelated speeds, so no two stars blink in step
				float tw = 0.72 + 0.28 * sin(time * look.z + look.y) * sin(time * look.z * 0.37 + look.y * 2.3);
				big = step(6.0, look.x);
				a = look.w * tw;
				c = tint;
				gl_PointSize = look.x * dpr * (0.9 + 0.1 * tw);
				gl_Position = vec4(px / res * 2.0 - 1.0, 0.0, 1.0);
			}`,
		fragmentShader: `
			uniform float fade; varying vec3 c; varying float a, big;
			void main() {
				vec2 q = gl_PointCoord * 2.0 - 1.0;
				float d = length(q);
				float dot_ = smoothstep(1.0, 0.35, d);
				float core = smoothstep(0.34, 0.12, d);
				float glow = pow(max(0.0, 1.0 - d), 2.5) * 0.55;
				float ray = max(0.0, 1.0 - d) * (smoothstep(0.09, 0.0, abs(q.x)) + smoothstep(0.09, 0.0, abs(q.y))) * 0.7;
				gl_FragColor = vec4(c, fade * a * mix(dot_, min(1.0, core + glow + ray), big));
			}`,
	});
	const sky = new Points(geo, skyMat);
	sky.frustumCulled = false;
	sky.renderOrder = -1;
	scene.add(sky);
	const comet = new Line(new BufferGeometry().setFromPoints([new Vector3(0, 0, 0), new Vector3(150, 60, 0)]), mat("paper", LineBasicMaterial, { transparent: true }));
	scene.add(comet);
	function playSky(time) {
		const u_ = skyMat.uniforms;
		u_.time.value = still ? 0 : time;
		u_.scroll.value = still ? 0 : scrollY / H;
		u_.res.value = [W, H];
		u_.reach.value = reach();
		u_.dpr.value = renderer.getPixelRatio();
		// stars are for the night; by day the page draws clouds instead
		skyMat.uniforms.fade.value = nightness();
		sky.visible = nightness() > 0.01;
		const u = (time % 5) / 1.2, n = Math.floor(time / 5);
		comet.visible = sky.visible && !still && u < 1;
		comet.position.set((rand(n, 31) - 0.3) * W - u * 500, H * (0.45 - rand(n, 32) * 0.4) - u * 200, -200);
		comet.material.opacity = (1 - u) * nightness();
	}

	const el = (q) => document.querySelector(q);
	const anchors = { hero: el(".stage"), march: el("#march"), balance: el("#balance"), deck: el(".deck"), ring: el("#rs") };
	// places a figure over its anchor on the page and scales it to fit
	function place(group, anchor, bw, bh) {
		const r = anchor.getBoundingClientRect();
		group.visible = r.bottom > -120 && r.top < H + 120;
		if (!group.visible) return false;
		const s = Math.min(1.15, r.width / bw, r.height / bh);
		group.scale.setScalar(s);
		group.position.set(r.left + r.width / 2 - W / 2, H / 2 - (r.top + r.height / 2), 0);
		return true;
	}

	// ---------- 6. the flight through the transformer lives in flight.js ----------
	const flight = createFlight({ still });
	const nav = el("nav"), section = el("#transformer"), captions = [...section.querySelectorAll(".xfcap li")];
	el("#xfswap").addEventListener("click", () => { el("#xfname").textContent = "asking about " + flight.swap(); });
	root.classList.toggle("still", still);

	// ---------- input ----------
	let px = 0, py = 0, rot = 0, drag = false, lx = 0, hover = false;
	addEventListener("pointermove", (e) => {
		if (!still) { px = e.clientX / W - 0.5; py = e.clientY / H - 0.5; }
		if (drag) { rot += (e.clientX - lx) * 0.006; lx = e.clientX; }
	}, { passive: true });
	const rs = anchors.ring;
	rs.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; });
	addEventListener("pointerup", () => { drag = false; });
	addEventListener("pointercancel", () => { drag = false; });
	rs.addEventListener("pointerenter", (e) => { hover = e.pointerType === "mouse"; });
	rs.addEventListener("pointerleave", () => { hover = false; });

	function resize() {
		W = canvas.clientWidth; H = canvas.clientHeight;
		renderer.setPixelRatio(Math.min(devicePixelRatio || 1, W <= 900 ? 1.5 : 2));
		renderer.setSize(W, H, false);
		camera.aspect = W / H;
		// one world unit equals one CSS pixel on the z = 0 plane, so 3D lines up with the page
		camera.position.z = H / 2 / Math.tan((camera.fov * Math.PI) / 360);
		camera.updateProjectionMatrix();
		const view = sun.shadow.camera, reach = Math.max(W, H) * 0.75;
		view.left = view.bottom = -reach;
		view.right = view.top = reach;
		view.near = 100;
		view.far = 7000;
		view.updateProjectionMatrix();
	}
	function recolour() {
		const s = getComputedStyle(root), v = (n) => s.getPropertyValue(n).trim();
		col = { hot: v("--hot"), cool: v("--cool"), paper: v("--paper"), dim: v("--dim"), card: v("--ink2"), body: v("--body") };
		tinted.forEach(([m, k]) => m.color.set(col[k]));
	}
	function repaint() {
		recolour();
		labels.forEach((paint) => paint());
		flight.repaint();
	}
	addEventListener("resize", resize);
	new MutationObserver(repaint).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
	// during a sunset the colours change every frame; labels are redrawn a little less often
	let blends = 0;
	addEventListener("eqsky", () => (window.eqNight == null || ++blends % 4 === 0 ? repaint() : recolour()));

	let last = performance.now(), raf = 0;
	const off = (why) => { cancelAnimationFrame(raf); root.classList.remove("gl", "still"); canvas.remove(); el("nav").classList.remove("night"); const s = document.getElementById("gl-status"); if (s) s.textContent = "3D off: " + why; };
	const began = last;
	function frame(now) {
		try { draw(now); } catch (e) { console.warn(e); return off("it hit an error"); }
		raf = requestAnimationFrame(frame);
	}
	function draw(now) {
		const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
		const time = still ? 0 : Math.max(0, now - began) / 1000, ease = 1 - Math.pow(0.002, dt);

		if (place(hero, anchors.hero, 500, 450)) {
			hero.rotation.set(0.14 - py * 0.3, -0.12 + px * 0.6, 0);
			playHero(time);
		}
		if (place(march, anchors.march, 760, 440)) {
			march.rotation.set(0.3, px * 0.3, 0);
			playMarch(time);
		}
		if (place(balance, anchors.balance, 720, 340)) {
			balance.rotation.set(0.16, px * 0.5 + Math.sin(time * 0.3) * 0.18, 0);
			playBalance(time, ease);
		}
		if (place(plant, anchors.deck, 500, anchors.deck.clientWidth < 600 ? 640 : 500)) {
			plant.position.x += 50 * plant.scale.x;
			plant.rotation.set(0.36, -0.5 + px * 0.4, 0);
			playPlant(time, ease);
		}
		if (place(table, anchors.ring, anchors.ring.clientWidth < 600 ? 760 : 620, 420)) {
			if (!drag && !hover && !still) rot -= dt * 0.35;
			table.rotation.x = 0.2;
			booths.forEach((g, i) => {
				const a = rot + (i * Math.PI) / 2;
				g.position.set(Math.sin(a) * 250, 0, Math.cos(a) * 250 - 150);
				g.scale.setScalar(0.72 + 0.28 * ((Math.cos(a) + 1) / 2));
			});
			table.children[0].position.z = -150;
		}

		playLight();
		playSky(time);

		renderer.setScissorTest(false);
		renderer.render(scene, camera);
		// the flight draws over the same canvas, clipped to its own section so it scrolls in and out cleanly
		const fr = section.getBoundingClientRect(), top = Math.max(0, fr.top), bottom = Math.min(H, fr.bottom);
		nav.classList.toggle("night", fr.top < 40 && fr.bottom > 70);
		if (bottom - top > 1) {
			const room = fr.height - H;
			const p = still ? 0.42 : room > 1 ? Math.min(1, Math.max(0, -fr.top / room)) : 0;
			const step = p < 0.14 ? 0 : p < 0.45 ? 1 : p < 0.74 ? 2 : 3;
			captions.forEach((li, i) => li.classList.toggle("on", i === step));
			flight.update(p, time, px, py, W / H);
			renderer.setScissorTest(true);
			renderer.setScissor(0, H - bottom, W, bottom - top);
			renderer.render(flight.scene, flight.camera);
		}
	}

	canvas.addEventListener("webglcontextlost", () => off("the graphics context was lost"));
	root.classList.add("gl");
	resize();
	repaint();
	document.fonts?.ready.then(repaint);
	raf = requestAnimationFrame(frame);
}
