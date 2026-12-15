import * as THREE from "three";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { createSlpSceneLayer } from "./slp-scene-3d.js";

const palette = [0xffc445, 0x49ddbc, 0xff8275, 0xc0a0ff, 0x80c8ff, 0xe9eaf0];
const worldPoint = (p) => new THREE.Vector3(p.xM ?? p.x, -(p.depthM ?? p.z ?? 0), -(p.yM ?? p.y));

function clearGroup(group) {
  group.traverse((obj) => {
    obj.geometry?.dispose();
    for (const material of [obj.material].flat().filter(Boolean)) {
      material.map?.dispose();
      material.dispose();
    }
  });
  group.clear();
}

function label(text, color = "#d7f7f4", width = 512) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = 96;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(5,29,35,0.85)";
  ctx.fillRect(0, 0, width, 96);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 7, 96);
  ctx.font = "600 36px sans-serif";
  if (ctx.measureText(text).width > width - 32) ctx.font = `600 ${Math.max(16, Math.floor(36 * (width - 32) / ctx.measureText(text).width))}px sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, width / 2, 49);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
  sprite.scale.set(13, 2.44, 1);
  sprite.renderOrder = 10;
  return sprite;
}

function createVehicle(color) {
  const root = new THREE.Group();
  const hull = new THREE.Group();
  root.add(hull);
  const paint = new THREE.MeshStandardMaterial({ color, roughness: 0.34, metalness: 0.3 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x172a30, roughness: 0.45, metalness: 0.65 });
  const silver = new THREE.MeshStandardMaterial({ color: 0xc8d7d8, roughness: 0.26, metalness: 0.75 });
  function mesh(geometry, material, position, scale) {
    const item = new THREE.Mesh(geometry, material.clone());
    item.position.set(...position);
    if (scale) item.scale.set(...scale);
    item.castShadow = true;
    hull.add(item);
    return item;
  }
  mesh(new THREE.SphereGeometry(1, 32, 20), paint, [0, 0, 0], [3.1, 0.73, 0.73]);
  mesh(new THREE.SphereGeometry(1, 24, 16), dark, [2.48, 0, 0], [0.66, 0.52, 0.52]);
  const band = mesh(new THREE.CylinderGeometry(0.745, 0.745, 0.3, 32), silver, [-0.7, 0, 0]);
  band.rotation.z = Math.PI / 2;
  mesh(new THREE.BoxGeometry(1.15, 0.08, 3.3), dark, [-1.8, 0, 0]);
  mesh(new THREE.BoxGeometry(1.2, 1.9, 0.08), paint, [-2, 0.25, 0]);
  mesh(new THREE.CylinderGeometry(0.075, 0.075, 1.3, 10), dark, [-0.4, 1.1, 0]);
  mesh(new THREE.SphereGeometry(0.18, 12, 8), silver, [0.7, -0.68, 0]);
  const duct = mesh(new THREE.TorusGeometry(0.58, 0.11, 10, 32), dark, [-3.05, 0, 0]);
  duct.rotation.y = Math.PI / 2;
  const propeller = new THREE.Group();
  propeller.position.x = -3.08;
  hull.add(propeller);
  for (let i = 0; i < 3; i++) {
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.95, 0.12), silver.clone());
    blade.rotation.x = i * Math.PI / 3;
    propeller.add(blade);
  }
  const ring = new THREE.Mesh(new THREE.RingGeometry(3.9, 4.03, 64), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.8 }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = -1.05;
  root.add(ring);
  const tag = label("AUV", `#${new THREE.Color(color).getHexString()}`);
  tag.position.set(0, 3.6, 0);
  root.add(tag);
  paint.dispose(); dark.dispose(); silver.dispose();
  return { root, hull, propeller, ring, tag };
}

function create({ canvas, onSelect, onPoint, onCameraChange }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.35;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x173e48);
  scene.fog = new THREE.FogExp2(0x24535b, 0.0038);
  scene.add(new THREE.HemisphereLight(0xb9ffff, 0x485c51, 2.3));
  const sun = new THREE.DirectionalLight(0xfff0d1, 3.2);
  sun.position.set(40, 70, 15);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(43, 1, 0.1, 1800);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 12;
  controls.maxDistance = 300;
  controls.maxPolarAngle = Math.PI * 0.84;
  const environment = new THREE.Group();
  const paths = new THREE.Group();
  scene.add(environment, paths);
  const vehicles = new Map();
  let limits, input, envKey = "", routeKey = "", mode = "perspective", frame, disposed = false;
  let surface, down, lastTime = performance.now(), lastFollow = null;
  let cssWidth = 0, cssHeight = 0;
  let replayLayer = null;
  let liveMode = "perspective";
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  controls.addEventListener("start", () => { if (mode !== "follow") mode = "custom"; });
  controls.addEventListener("change", () => {
    const span = replayLayer?.width ?? Math.max(limits?.widthM || 100, limits?.lengthM || 60);
    const reference = mode === "follow" ? (replayLayer ? 93 : 31) : span * 1.4;
    onCameraChange?.(mode, Math.round(reference / camera.position.distanceTo(controls.target) * 100));
  });

  function line(points, color, group = paths, dashed = false, opacity = 1) {
    if (points.length < 2) return;
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    const material = dashed
      ? new THREE.LineDashedMaterial({ color, dashSize: 1.4, gapSize: 0.85, transparent: true, opacity })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    const result = new THREE.Line(geometry, material);
    result.computeLineDistances();
    group.add(result);
  }

  function rebuildEnvironment() {
    clearGroup(environment);
    const { widthM: w, lengthM: l, maxDepthM: d } = limits;
    const terrain = new THREE.PlaneGeometry(w + 60, l + 60, 80, 64);
    terrain.rotateX(-Math.PI / 2);
    const positions = terrain.attributes.position;
    const colors = [];
    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i), z = positions.getZ(i);
      const wave = Math.sin(x * 0.18) * Math.cos(z * 0.14) + 0.3 * Math.sin(z * 0.9 + x * 0.3);
      positions.setY(i, -d - 2 + wave * 0.65);
      const c = new THREE.Color().setRGB(0.26 + wave * 0.025, 0.38 + wave * 0.03, 0.32 + wave * 0.02);
      colors.push(c.r, c.g, c.b);
    }
    terrain.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    terrain.computeVertexNormals();
    const bottom = new THREE.Mesh(terrain, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.96 }));
    bottom.position.set(w / 2, 0, -l / 2);
    environment.add(bottom);
    // The surface is a translucent reference plane; terrain is illustrative, not bathymetry.
    surface = new THREE.Mesh(new THREE.PlaneGeometry(w, l, 40, 28), new THREE.MeshStandardMaterial({ color: 0x77dddc, transparent: true, opacity: 0.09, side: THREE.DoubleSide, roughness: 0.24, metalness: 0.25, depthWrite: false }));
    surface.rotation.x = -Math.PI / 2;
    surface.position.set(w / 2, 0, -l / 2);
    environment.add(surface);
    for (let x = 0; x <= w; x += 10) line([new THREE.Vector3(x, -d + 0.05, 0), new THREE.Vector3(x, -d + 0.05, -l)], 0x8fc7ba, environment, false, 0.23);
    for (let y = 0; y <= l; y += 10) line([new THREE.Vector3(0, -d + 0.05, -y), new THREE.Vector3(w, -d + 0.05, -y)], 0x8fc7ba, environment, false, 0.23);
    for (const depth of [0, d]) {
      line([[0,-depth,0],[w,-depth,0],[w,-depth,-l],[0,-depth,-l],[0,-depth,0]].map(p=>new THREE.Vector3(...p)), 0xa1eee0, environment, false, 0.5);
    }
    for (const [x, y] of [[0,0],[w,0],[w,l],[0,l]]) {
      line([new THREE.Vector3(x,0,-y),new THREE.Vector3(x,-d,-y)], 0x94d5cd, environment, true, 0.5);
    }
    for (let depth = 0; depth <= d; depth += 5) {
      const text = label(`${depth} m`, "#b8dedb", 256);
      text.scale.set(6, 2.25, 1);
      text.position.set(-5, -depth, 0);
      environment.add(text);
    }
    const north = label("N / +Y", "#b8dedb", 256);
    north.scale.set(8, 3, 1); north.position.set(w / 2, -d, -l - 6); environment.add(north);
    preset(mode);
  }

  function preset(value) {
    mode = value;
    lastFollow = null;
    if (replayLayer) {
      const { width, length, floor } = replayLayer;
      const center = new THREE.Vector3(width / 2, floor / 2, -length / 2);
      const direction = (mode === "top" ? new THREE.Vector3(0, 1, 0.001) : new THREE.Vector3(0.4, 0.98, 0.68)).normalize();
      const right = new THREE.Vector3().crossVectors(camera.up, direction).normalize();
      const up = new THREE.Vector3().crossVectors(direction, right);
      const tanVertical = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.76;
      const tanHorizontal = tanVertical * (cssWidth / Math.max(1, cssHeight) || 1);
      let distance = 0;
      for (const x of [-width / 2, width / 2]) {
        for (const y of [floor / 2, -floor / 2]) {
          for (const z of [-length / 2, length / 2]) {
            const corner = new THREE.Vector3(x, y, z);
            distance = Math.max(distance, corner.dot(direction) +
              Math.max(Math.abs(corner.dot(right)) / tanHorizontal, Math.abs(corner.dot(up)) / tanVertical));
          }
        }
      }
      controls.target.copy(center);
      camera.position.copy(center).addScaledVector(direction, distance);
      controls.update();
      return;
    }
    if (!limits) return;
    const center = new THREE.Vector3(limits.widthM / 2, -limits.maxDepthM * 0.36, -limits.lengthM / 2);
    controls.target.copy(center);
    camera.up.set(0, 1, 0);
    const span = Math.max(limits.widthM, limits.lengthM);
    if (mode === "top") camera.position.copy(center).add(new THREE.Vector3(0, span * 1.45, 0.001));
    else camera.position.copy(center).add(new THREE.Vector3(span * 0.8, span * 0.65, span * 0.96));
    controls.update();
  }

  function update(data) {
    input = data;
    limits = data.limits;
    const key = JSON.stringify(limits);
    if (envKey !== key) { envKey = key; rebuildEnvironment(); }
    const now = performance.now();
    const ids = new Set(data.vehicles.map(v=>v.id));
    for (const [id, v] of vehicles) if (!ids.has(id)) { clearGroup(v.root); scene.remove(v.root); vehicles.delete(id); }
    data.vehicles.forEach((v, index) => {
      const pose = { x: v.x, y: v.y, z: v.z, heading: Number(v.heading) || 0 };
      let visual = vehicles.get(v.id);
      if (!visual) {
        visual = { ...createVehicle(palette[index % palette.length]), from: pose, to: pose, started: now, pose };
        vehicles.set(v.id, visual);
        visual.root.userData.vehicleId = v.id;
        scene.add(visual.root);
      }
      if (JSON.stringify(pose) !== JSON.stringify(visual.to)) {
        const previous = window.SceneMotion.interpolatePose(visual.from, visual.to, (now - visual.started) / window.SceneMotion.SAMPLE_INTERVAL_MS);
        const jump = Math.hypot(pose.x - previous.x, pose.y - previous.y, pose.z - previous.z);
        visual.from = jump > 20 ? pose : previous;
        visual.to = pose;
        visual.started = now;
      }
      visual.moving = Math.hypot(visual.to.x - visual.from.x, visual.to.y - visual.from.y, visual.to.z - visual.from.z) > 0.001;
      visual.ring.visible = v.id === data.selectedId;
      const safetyActive = v.safetyAction && v.safetyAction !== "PASS_THROUGH";
      const text = `${v.id.toUpperCase()}   ${v.z.toFixed(1)} m${safetyActive ? " / " + v.safetyAction : ""}`;
      visual.ring.material.color.set(safetyActive ? 0xff7464 : palette[index % palette.length]);
      if (text !== visual.labelText) {
        visual.labelText = text;
        const next = label(text, safetyActive ? "#ff8b79" : `#${new THREE.Color(palette[index % palette.length]).getHexString()}`);
        visual.tag.material.map.dispose(); visual.tag.material.dispose();
        visual.tag.material = next.material;
      }
    });
    const keyRoutes = JSON.stringify([data.routes, data.trails, data.draft, data.showDraft]);
    if (keyRoutes !== routeKey) {
      routeKey = keyRoutes;
      clearGroup(paths);
      for (const route of data.routes || []) {
        const points = route.points.map(worldPoint);
        line(points, route.color || 0xffd772, paths, true, 0.9);
        if (points.length) {
          const goal = new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.14, 8, 40), new THREE.MeshBasicMaterial({ color: route.color || 0xffd772 }));
          goal.rotation.x = Math.PI / 2;
          goal.position.copy(points.at(-1)); paths.add(goal);
          const p = points.at(-1);
          line([p, new THREE.Vector3(p.x, -limits.maxDepthM, p.z)], route.color || 0xffd772, paths, true, 0.3);
        }
      }
      for (const trail of data.trails || []) line(trail.points.map(worldPoint), trail.color || 0x6ee7d0);
      const draft = data.showDraft ? data.draft : null;
      if (draft?.taskType === "waypoints" && Array.isArray(draft.vehicleRoutes)) {
        for (const route of draft.vehicleRoutes) {
          if (!draft.participants.includes(route.vehicleId)) continue;
          const color = palette[(Number(route.vehicleId.slice(-2)) - 1) % palette.length];
          line(route.waypoints.map(worldPoint), color, paths, true, 0.85);
        }
      }
      const draftPoints = draft?.taskType === "waypoints" ? draft.waypoints : [draft?.taskType === "formation" ? draft.leaderTarget : draft?.taskType === "goto" ? draft.target : null];
      if (draft?.taskType === "grid-search") {
        const { minXM: x, minYM: y, maxXM: x2, maxYM: y2 } = draft.area;
        line([[x,y],[x2,y],[x2,y2],[x,y2],[x,y]].map(([xM,yM])=>worldPoint({xM,yM,depthM:draft.depthM})), 0xffffff, paths, true, 0.8);
      }
      if (draftPoints.filter(Boolean).length > 1) line(draftPoints.map(worldPoint), 0xffffff, paths, true, 0.65);
      for (const point of draftPoints.filter(Boolean)) {
        const target = new THREE.Mesh(new THREE.OctahedronGeometry(0.75), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
        target.position.copy(worldPoint(point)); paths.add(target);
      }
    }
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return false;
    if (cssWidth !== rect.width || cssHeight !== rect.height) {
      cssWidth = rect.width; cssHeight = rect.height;
      renderer.setSize(cssWidth, cssHeight, false);
      // Frame the navigable space left of the editor and below the HUD.
      const editor = document.querySelector(".mission-layout > .mission-editor");
      const desktop = editor && getComputedStyle(editor).position === "absolute";
      if (desktop && !replayLayer) {
        const usableWidth = Math.max(260, editor.getBoundingClientRect().left - rect.left - 36);
        const usableHeight = Math.max(260, cssHeight - 450);
        camera.setViewOffset(usableWidth, usableHeight, -18, -300, cssWidth, cssHeight);
      } else {
        camera.clearViewOffset();
        camera.aspect = cssWidth / cssHeight;
      }
      camera.updateProjectionMatrix();
      if (replayLayer && (mode === "top" || mode === "perspective")) preset(mode);
    }
    return true;
  }

  function animate(now) {
    if (disposed) return;
    frame = requestAnimationFrame(animate);
    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;
    if (document.hidden || !canvas.getClientRects().length || !resize()) return;
    if (!replayLayer) vehicles.forEach((v) => {
      v.pose = window.SceneMotion.interpolatePose(v.from, v.to, (now - v.started) / window.SceneMotion.SAMPLE_INTERVAL_MS);
      v.root.position.copy(worldPoint(v.pose));
      v.hull.rotation.y = v.pose.heading * Math.PI / 180;
      v.tag.visible = mode !== "follow" || v.root.userData.vehicleId === input?.selectedId;
      const labelWidth = Math.min(13, camera.position.distanceTo(v.root.position) * 0.2);
      v.tag.scale.set(labelWidth, labelWidth * 96 / 512, 1);
      if (v.moving && now - v.started < window.SceneMotion.SAMPLE_INTERVAL_MS + 100) v.propeller.rotation.x += dt * 24;
    });
    if (mode === "follow") {
      const position = replayLayer ? replayLayer.selected() : vehicles.get(input?.selectedId)?.root.position;
      if (position) {
        if (!lastFollow) {
          camera.position.copy(position).addScaledVector(new THREE.Vector3(18, 12, 22), replayLayer ? 3 : 1);
          controls.target.copy(position);
        } else {
          const delta = position.clone().sub(lastFollow);
          camera.position.add(delta); controls.target.add(delta);
        }
        lastFollow = position.clone();
      }
    }
    if (surface && !replayLayer) {
      const p = surface.geometry.attributes.position;
      for (let i = 0; i < p.count; i++) p.setZ(i, Math.sin(p.getX(i) * 0.22 + now * 0.0007) * Math.cos(p.getY(i) * 0.18 + now * 0.0005) * 0.16);
      p.needsUpdate = true;
    }
    controls.update();
    replayLayer?.updateLabels(camera, cssHeight, mode === "follow");
    renderer.render(scene, camera);
  }
  function pointerDown(event) { down = { x: event.clientX, y: event.clientY }; }
  function pointerUp(event) {
    if (!down || Math.hypot(event.clientX - down.x, event.clientY - down.y) > 5 || (!input && !replayLayer)) return;
    down = null;
    const rect = canvas.getBoundingClientRect();
    pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(replayLayer?.targets ?? [...vehicles.values()].map(v => v.root), true);
    if (hits.length) {
      let item = hits[0].object;
      while (item && !item.userData.vehicleId) item = item.parent;
      if (item) {
        if (replayLayer) replayLayer.select(item.userData.vehicleId);
        else onSelect(item.userData.vehicleId);
        return;
      }
    }
    if (replayLayer) return;
    const depth = Number(input.draft?.target?.depthM ?? input.draft?.depthM ?? 4);
    const hit = raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0), depth), new THREE.Vector3());
    if (hit && hit.x >= 0 && hit.x <= limits.widthM && -hit.z >= 0 && -hit.z <= limits.lengthM) onPoint({ x: hit.x, y: -hit.z });
  }
  canvas.addEventListener("pointerdown", pointerDown);
  canvas.addEventListener("pointerup", pointerUp);
  frame = requestAnimationFrame(animate);
  function setReplay(frame) {
    if (!frame && !replayLayer) return;
    if (frame && replayLayer?.data === frame.data) {
      replayLayer.update(frame);
      return;
    }
    if (replayLayer) {
      scene.remove(replayLayer.group);
      clearGroup(replayLayer.group);
    } else {
      liveMode = mode === "custom" ? "perspective" : mode;
    }
    replayLayer = frame ? createSlpSceneLayer(frame.data, createVehicle, label) : null;
    const replaying = Boolean(replayLayer);
    environment.visible = paths.visible = !replaying;
    vehicles.forEach(vehicle => { vehicle.root.visible = !replaying; });
    scene.fog.density = replaying ? 0.00033 : 0.0038;
    scene.background.setHex(replaying ? 0x142e3a : 0x173e48);
    controls.maxDistance = replaying ? 2100 : 300;
    camera.far = replaying ? 4200 : 1800;
    camera.updateProjectionMatrix();
    if (replayLayer) {
      scene.add(replayLayer.group);
      replayLayer.update(frame);
    }
    cssWidth = 0;
    preset(replaying ? "perspective" : liveMode);
  }
  return {
    update, preset, setReplay,
    snapshot: () => ({
      mode, frames: renderer.info.render.frame, triangles: renderer.info.render.triangles,
      ...(replayLayer ? { source: "slp-cir", ...replayLayer.snapshot() } : { poses: [...vehicles].map(([id, v]) => ({ id, ...v.pose })) })
    }),
    dispose() {
      disposed = true; cancelAnimationFrame(frame); controls.dispose();
      canvas.removeEventListener("pointerdown", pointerDown); canvas.removeEventListener("pointerup", pointerUp);
      clearGroup(scene); renderer.dispose();
    }
  };
}

window.AuvScene3D = { create };
window.dispatchEvent(new Event("resize"));
