import * as THREE from "three";

const colors = [0x73cdff, 0xffc479, 0x6fedbf, 0xe9b6fa, 0xebda7e];
const covered = [59, 131, 123, 255];
const residual = [237, 104, 83, 255];
const untouched = [41, 66, 80, 255];

function countThrough(items, value, key) {
  let start = 0;
  let end = items.length;
  while (start < end) {
    const middle = (start + end) >>> 1;
    if (key(items[middle]) <= value) start = middle + 1;
    else end = middle;
  }
  return start;
}

function makeLine(vertices, color, opacity, segmented = false) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  const material = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  return segmented ? new THREE.LineSegments(geometry, material) : new THREE.Line(geometry, material);
}

function appendTakeoverSegment(vertices, from, to, y) {
  const dx = to[1] - from[1];
  const dz = from[2] - to[2];
  const length = Math.hypot(dx, dz);
  if (!length) return false;
  const halfWidth = 2.2;
  const ox = -dz * halfWidth / length;
  const oz = dx * halfWidth / length;
  const a = [from[1] + ox, y, -from[2] + oz];
  const b = [from[1] - ox, y, -from[2] - oz];
  const c = [to[1] + ox, y, -to[2] + oz];
  const d = [to[1] - ox, y, -to[2] - oz];
  vertices.push(...a, ...b, ...c, ...c, ...b, ...d);
  return true;
}

export function createSlpSceneLayer(data, makeVehicle, makeLabel) {
  const group = new THREE.Group();
  const { cols, rows, resolutionM, faultCells, firstCover } = data.grid;
  const width = cols * resolutionM;
  const length = rows * resolutionM;
  const depth = data.depthM;
  const floor = -depth - 4;
  const faults = new Set(faultCells);
  const pixels = new Uint8Array(cols * rows * 4);
  const texture = new THREE.DataTexture(pixels, cols, rows);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  const grid = new THREE.Mesh(new THREE.PlaneGeometry(width, length), new THREE.MeshBasicMaterial({
    map: texture, alphaTest: 0.5, toneMapped: false
  }));
  grid.rotation.x = -Math.PI / 2;
  grid.position.set(width / 2, floor, -length / 2);
  group.add(grid);

  const boundary = [...data.boundary, data.boundary[0]];
  for (const [y, opacity] of [[floor, 0.92], [0, 0.38]]) {
    group.add(makeLine(boundary.flatMap(point => [point.x, y + 0.05, -point.y]), 0x9dcbcf, opacity));
  }
  group.add(makeLine(data.boundary.flatMap(point => [point.x, floor, -point.y, point.x, 0, -point.y]), 0x9dcbcf, 0.2, true));
  for (const obstacle of data.obstacles) {
    const polygon = new THREE.Shape(obstacle.map(point => new THREE.Vector2(point.x, point.y)));
    polygon.closePath();
    const geometry = new THREE.ExtrudeGeometry(polygon, { depth: 13, bevelEnabled: false });
    geometry.rotateX(-Math.PI / 2);
    const block = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x6c858d, roughness: 0.95 }));
    block.position.y = floor;
    group.add(block);
  }

  const tracks = Object.entries(data.tracks).map(([id, samples], index) => {
    const color = colors[index % colors.length];
    const revisions = new Set(data.takeoverRevisions[id]);
    const samplePoint = row => [row[1], -depth - 1.7, -row[2]];
    const track = makeLine(samples.flatMap(samplePoint), color, 0.44);
    const takeoverVertices = [];
    const takeoverIndices = [];
    for (let i = 1; i < samples.length; i++) {
      const revision = samples[i][4];
      if (revision !== samples[i - 1][4] || !revisions.has(revision)) continue;
      if (appendTakeoverSegment(takeoverVertices, samples[i - 1], samples[i], -depth - 1.5)) {
        takeoverIndices.push(i);
      }
    }
    const takeoverGeometry = new THREE.BufferGeometry();
    takeoverGeometry.setAttribute("position", new THREE.Float32BufferAttribute(takeoverVertices, 3));
    const takeover = new THREE.Mesh(takeoverGeometry,
      new THREE.MeshBasicMaterial({ color: 0xd6a5fc, side: THREE.DoubleSide, fog: false, toneMapped: false }));
    const vehicle = makeVehicle(color);
    vehicle.hull.scale.setScalar(2.6);
    vehicle.ring.scale.setScalar(2.6);
    vehicle.root.userData.vehicleId = id;
    vehicle.tag.material.map.dispose();
    vehicle.tag.material.dispose();
    vehicle.tag.material = makeLabel(id.toUpperCase(), "#" + new THREE.Color(color).getHexString(), 256).material;
    group.add(track, takeover, vehicle.root);
    return { id, color, samples, track, takeover, takeoverIndices, vehicle, pose: null };
  });

  const signal = makeLine(new Float32Array(25 * 3), 0xffd977, 1);
  signal.frustumCulled = false;
  const packetLabels = new Map([["probe", "Probe"], ["ack", "ACK"], ["page", "任务页"]].map(([kind, text]) => {
    const sprite = makeLabel(text, "#ffdc88", 256);
    sprite.scale.set(28, 10.5, 1);
    group.add(sprite);
    return [kind, sprite];
  }));
  group.add(signal);
  let currentTime = -Infinity;
  let stage;
  let selectedId = tracks[0].id;

  function select(id) {
    selectedId = id;
    for (const track of tracks) track.vehicle.ring.visible = track.id === id || track.pose?.failed === true;
  }

  function update(frame) {
    if (frame.time === currentTime && frame.stage === stage) return;
    const arrivals = { probe: data.events.probe, ack: data.events.ack, page: data.events.page };
    if (frame.stage !== stage) {
      const focus = ({ fault: data.events.fault?.boat, commit: data.events.commit?.boat })[frame.stage] ?? arrivals[frame.stage]?.receiver;
      if (focus) select(focus);
    }
    currentTime = frame.time;
    stage = frame.stage;
    for (const track of tracks) {
      const end = Math.max(0, countThrough(track.samples, currentTime, row => row[0]) - 1);
      const a = track.samples[end];
      const b = track.samples[end + 1] ?? a;
      const failed = track.id === data.faultBoat && currentTime >= (data.events.fault?.time ?? Infinity);
      const t = b[0] === a[0] || failed ? 0 : Math.max(0, Math.min(1, (currentTime - a[0]) / (b[0] - a[0])));
      const x = THREE.MathUtils.lerp(a[1], b[1], t);
      const y = THREE.MathUtils.lerp(a[2], b[2], t);
      track.pose = { id: track.id, x, y, z: depth, failed };
      track.vehicle.root.position.set(x, -depth, -y);
      const fallback = track.samples[Math.max(0, end - 1)];
      const heading = Math.atan2(b[2] - fallback[2], b[1] - fallback[1]);
      if (Number.isFinite(a[6])) track.vehicle.hull.rotation.y = a[6];
      else if (b[1] !== fallback[1] || b[2] !== fallback[2]) track.vehicle.hull.rotation.y = heading;
      track.vehicle.ring.material.color.setHex(failed ? 0xff6158 : track.color);
      track.track.geometry.setDrawRange(0, end + 1);
      track.takeover.geometry.setDrawRange(0, countThrough(track.takeoverIndices, end, index => index) * 6);
    }
    select(selectedId);

    for (let i = 0; i < firstCover.length; i++) {
      const first = firstCover[i];
      if (first === null) continue;
      const missed = currentTime >= (data.events.fault?.time ?? Infinity) && faults.has(i);
      pixels.set(first <= currentTime ? covered : missed ? residual : untouched, i * 4);
    }
    texture.needsUpdate = true;

    const event = arrivals[stage];
    const activePacket = event && currentTime <= event.time + 1;
    signal.visible = Boolean(activePacket);
    for (const label of packetLabels.values()) label.visible = false;
    if (activePacket) {
      const sender = tracks.find(track => track.id === event.sender).vehicle.root.position;
      const receiver = tracks.find(track => track.id === event.receiver).vehicle.root.position;
      const control = sender.clone().lerp(receiver, 0.5);
      control.y += Math.min(28, sender.distanceTo(receiver) * 0.2);
      const arc = new THREE.QuadraticBezierCurve3(sender, control, receiver);
      const points = signal.geometry.attributes.position;
      arc.getPoints(24).forEach((point, index) => points.setXYZ(index, point.x, point.y, point.z));
      points.needsUpdate = true;
      const label = packetLabels.get(stage);
      label.position.copy(arc.getPoint(0.5)).y += 7;
      label.visible = true;
    }
  }

  function updateLabels(camera, height, following) {
    const pixelScale = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / height;
    const labelWidthPx = camera.aspect < 0.83 ? 51 : 68;
    for (const track of tracks) {
      const { root, tag } = track.vehicle;
      const widthM = labelWidthPx * pixelScale * camera.position.distanceTo(root.position);
      const heightM = widthM * 96 / 256;
      tag.scale.set(widthM, heightM, 1);
      tag.position.y = 4 + heightM * 0.6;
      tag.visible = !following || track.id === selectedId;
    }
  }

  return {
    group, width, length, floor, update, select, updateLabels, data,
    targets: tracks.map(track => track.vehicle.root),
    selected: () => tracks.find(track => track.id === selectedId)?.vehicle.root.position,
    snapshot: () => ({ recordedTime: currentTime, poses: tracks.map(track => track.pose) })
  };
}
