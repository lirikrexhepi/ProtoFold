/**
 * Three.js WebGL 3D Molecular Renderer
 *
 * Implements:
 * - Watertight continuous superellipse-extruded 3D Cartoon mesh (sculpted thick alpha-helix
 *   spirals wrapped tangent to the helix cylinder, 1-2-1 pleat-smoothed flat beta-strands with
 *   beveled 3D arrowheads, and smooth parallel-transport cylindrical coil tubes)
 * - Per-vertex 3D cavity ambient occlusion (gives authentic Mol* sculptural depth)
 * - Camera-locked 3-point + rim molecular studio lighting & ACES Filmic tone mapping
 * - Studio Pearl (Mol* default), Secondary Structure, N->C Rainbow, and AlphaFold pLDDT coloring
 * - High-craft InstancedMesh 3D Ball-and-Stick atoms & Cartoon+Sidechains ("Both") mode
 * - 3D dashed backbone H-bonds & golden Cys-Cys disulfide bridges
 * - Zero-autozoom damped orbit/pan/zoom camera + accurate bounding-sphere framing + 3D floor grid
 * - Interactive 3D raycast residue picking
 */

import * as THREE from "/vendor/three.module.min.js";

const CPK_HEX = {
  C: 0x3a3d45,
  N: 0x2f63eb,
  O: 0xe33d32,
  H: 0xe6eaf0,
  S: 0xe5b822,
};
const CPK_RAD = { C: 0.34, N: 0.32, O: 0.31, H: 0.21, S: 0.39 };

function v3(p) {
  return new THREE.Vector3(p[0], p[1], p[2]);
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function plddtColor(score) {
  // Official AlphaFold2 pLDDT color map
  if (score >= 90) return new THREE.Color(0x0053d6);
  if (score >= 70) return new THREE.Color(0x65cbf3);
  if (score >= 50) return new THREE.Color(0xffdb13);
  return new THREE.Color(0xff7d45);
}

function rainbowColor(t) {
  // Smooth perceptual spectral ramp (cobalt -> cyan -> emerald -> gold -> coral)
  const stops = [
    [0.00, 0x3b6ef5],
    [0.25, 0x22b8cf],
    [0.50, 0x38c97a],
    [0.75, 0xf2b738],
    [1.00, 0xe8554e],
  ];
  const cl = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (cl <= t1) {
      const f = (cl - t0) / Math.max(1e-6, t1 - t0);
      return new THREE.Color(c0).lerp(new THREE.Color(c1), f);
    }
  }
  return new THREE.Color(stops[stops.length - 1][1]);
}

function residueColor(resIdx, n, ss, plddt, colorMode, theme, solidHex = null) {
  if (solidHex != null) {
    return new THREE.Color(solidHex);
  }
  if (colorMode === "plddt") {
    return plddtColor(plddt ?? 78);
  }
  if (colorMode === "rainbow") {
    return rainbowColor(resIdx / Math.max(1, n - 1));
  }
  if (colorMode === "ss") {
    if (ss === "H") return new THREE.Color(theme === "dark" ? 0xe5637a : 0xd94b66);
    if (ss === "E") return new THREE.Color(theme === "dark" ? 0x548ef7 : 0x3874e6);
    return new THREE.Color(theme === "dark" ? 0xb4bcc8 : 0x8e98a8);
  }
  // "studio" - sculpted ceramic monochrome
  if (theme === "dark") {
    if (ss === "H") return new THREE.Color(0xdde1e7);
    if (ss === "E") return new THREE.Color(0xcfd5de);
    return new THREE.Color(0xb6bdc8);
  }
  // Light Studio ceramic slate-pearl with high sculptural legibility against white
  if (ss === "H") return new THREE.Color(0x525d70);
  if (ss === "E") return new THREE.Color(0x3f4c63);
  return new THREE.Color(0x7c8799);
}

/**
 * Build Mol*-style continuous extruded 3D Cartoon BufferGeometry.
 * Returns { geometry, sampleResIdx, bounds }
 */
function buildMolstarCartoonGeometry(coords, backbone, seq, colorMode, theme, hoverResIdx, solidHex = null) {
  const n = coords.length;
  if (n < 2) return null;

  const hasBB = backbone && backbone.length === n;

  // Center coordinates cleanly
  const center = new THREE.Vector3();
  const rawCA = coords.map(p => {
    const vec = new THREE.Vector3(p[0], p[1], p[2]);
    center.add(vec);
    return vec;
  });
  center.divideScalar(n);
  const caPts = rawCA.map(p => p.clone().sub(center));

  const ssArr = [];
  const plddtArr = [];
  const coVecs = [];
  for (let i = 0; i < n; i++) {
    ssArr.push(hasBB ? (backbone[i].ss || "C") : "C");
    plddtArr.push(hasBB && backbone[i].plddt != null ? backbone[i].plddt : 78.0);
    if (hasBB && backbone[i].O && backbone[i].C) {
      const co = v3(backbone[i].O).sub(v3(backbone[i].C));
      coVecs.push(co.lengthSq() > 1e-6 ? co.normalize() : new THREE.Vector3(0, 1, 0));
    } else {
      coVecs.push(null);
    }
  }

  // Step 1: Control-point smoothing (Mol* pleat smoothing for beta-strands + gentle helix smooth)
  let guidePts = caPts.map(p => p.clone());
  // Two passes of 1-2-1 Laplacian smoothing on interior beta-strand residues eliminates zig-zag pleats!
  for (let pass = 0; pass < 2; pass++) {
    const nextPts = guidePts.map(p => p.clone());
    for (let i = 1; i < n - 1; i++) {
      if (ssArr[i] === "E") {
        nextPts[i]
          .copy(guidePts[i - 1])
          .multiplyScalar(0.25)
          .addScaledVector(guidePts[i], 0.50)
          .addScaledVector(guidePts[i + 1], 0.25);
      } else if (pass === 0 && ssArr[i] === "H" && ssArr[i - 1] === "H" && ssArr[i + 1] === "H") {
        // Gentle smoothing on interior helix residues keeps sleek spiral without shrinking radius
        nextPts[i]
          .copy(guidePts[i - 1])
          .multiplyScalar(0.08)
          .addScaledVector(guidePts[i], 0.84)
          .addScaledVector(guidePts[i + 1], 0.08);
      }
    }
    guidePts = nextPts;
  }

  // Step 2: Compute per-residue ribbon width vector (B_width) in exact Mol* convention:
  //   - Helix (H): flat face normal points radially OUTWARD from helix cylinder; width lies ALONG helix axis!
  //   - Sheet (E): width lies IN the sheet plane (aligned carbonyl O-C, alternating signs flipped); normal perpendicular!
  //   - Coil (C): parallel-transported smoothly between neighbors!
  const resTang = [];
  const resWidth = [];
  for (let i = 0; i < n; i++) {
    const prev = i > 0 ? guidePts[i - 1] : guidePts[0].clone().multiplyScalar(2).sub(guidePts[1]);
    const next = i < n - 1 ? guidePts[i + 1] : guidePts[n - 1].clone().multiplyScalar(2).sub(guidePts[n - 2]);
    resTang.push(next.clone().sub(prev).normalize());
  }

  for (let i = 0; i < n; i++) {
    const T = resTang[i];
    let W = new THREE.Vector3();

    if (ssArr[i] === "H") {
      // Curvature vector from CA points radially INWARD -> negate for radially OUTWARD face normal!
      if (i > 0 && i < n - 1) {
        const mid = caPts[i - 1].clone().add(caPts[i + 1]).multiplyScalar(0.5);
        const radialOut = caPts[i].clone().sub(mid);
        if (radialOut.lengthSq() > 1e-5) {
          radialOut.normalize();
          W.crossVectors(T, radialOut);
        }
      }
      if (W.lengthSq() < 1e-5 && coVecs[i]) {
        // Fallback: carbonyl C=O in an alpha-helix points directly along the helix axis!
        W.copy(coVecs[i]);
      }
    } else if (ssArr[i] === "E") {
      if (coVecs[i]) {
        // Carbonyl O-C lies in the beta-sheet plane (perpendicular to strand tangent)
        W.copy(coVecs[i]);
      } else if (i > 0 && i < n - 1) {
        const prevD = caPts[i].clone().sub(caPts[i - 1]);
        const nextD = caPts[i + 1].clone().sub(caPts[i]);
        W.crossVectors(prevD, nextD);
      }
    } else if (coVecs[i]) {
      W.copy(coVecs[i]);
    }

    // Orthogonalize W against tangent T
    W.addScaledVector(T, -W.dot(T));
    if (W.lengthSq() < 1e-5) {
      const ref = Math.abs(T.y) < 0.85 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
      W.crossVectors(T, ref);
    }
    W.normalize();
    resWidth.push(W);
  }

  // Flip alternating peptide plane signs so ribbon NEVER flips 180 deg along strand/helix!
  for (let i = 1; i < n; i++) {
    if (resWidth[i].dot(resWidth[i - 1]) < 0) {
      resWidth[i].negate();
    }
  }
  // Smooth width vectors within helices & sheets for silk-smooth untwisted ribbons
  const smoothW = resWidth.map(v => v.clone());
  for (let pass = 0; pass < 2; pass++) {
    const tmpW = smoothW.map(v => v.clone());
    for (let i = 1; i < n - 1; i++) {
      if (ssArr[i] === "H" || ssArr[i] === "E") {
        tmpW[i]
          .copy(smoothW[i - 1]).multiplyScalar(0.25)
          .addScaledVector(smoothW[i], 0.50)
          .addScaledVector(smoothW[i + 1], 0.25);
        tmpW[i].addScaledVector(resTang[i], -tmpW[i].dot(resTang[i]));
        if (tmpW[i].lengthSq() > 1e-6) tmpW[i].normalize();
      }
    }
    for (let i = 0; i < n; i++) smoothW[i].copy(tmpW[i]);
  }

  // Identify contiguous beta-sheet runs for clean 3D arrowheads
  const sheetRuns = [];
  for (let i = 0; i < n; ) {
    if (ssArr[i] === "E") {
      let j = i;
      while (j < n && ssArr[j] === "E") j++;
      if (j - i >= 3) sheetRuns.push({ start: i, end: j - 1 });
      i = j;
    } else {
      i++;
    }
  }

  // Step 3: Dense centripetal Catmull-Rom spline sampling
  const spline = new THREE.CatmullRomCurve3(guidePts, false, "centripetal", 0.5);
  const subPerRes = 12;
  const totalSamples = (n - 1) * subPerRes + 1;

  const samples = [];
  let prevT = null;
  let prevB = null;

  for (let s = 0; s < totalSamples; s++) {
    const uRes = s / subPerRes; // 0 .. n-1
    const uNorm = s / Math.max(1, totalSamples - 1);
    const pos = spline.getPoint(uNorm);
    const T = spline.getTangent(uNorm).normalize();

    const idx0 = Math.min(n - 2, Math.floor(uRes));
    const frac = uRes - idx0;
    const resIdx = Math.min(n - 1, Math.round(uRes));
    const ss = ssArr[resIdx];

    // Interpolate smooth guide width vector & apply parallel transport for coils
    let B;
    if (ss === "C" && prevT && prevB) {
      // Bishop parallel transport frame for twist-free smooth coil tubes
      const rotAxis = new THREE.Vector3().crossVectors(prevT, T);
      const sinA = rotAxis.length();
      B = prevB.clone();
      if (sinA > 1e-5) {
        const angle = Math.asin(Math.min(1, sinA));
        B.applyAxisAngle(rotAxis.normalize(), angle);
      }
      // Gently pull toward upcoming H/E ribbon orientation near boundaries
      const targetB = smoothW[idx0].clone().lerp(smoothW[idx0 + 1], frac);
      targetB.addScaledVector(T, -targetB.dot(T));
      if (targetB.lengthSq() > 1e-6) {
        targetB.normalize();
        if (targetB.dot(B) < 0) targetB.negate();
        const nearHE =
          (resIdx > 0 && ssArr[resIdx - 1] !== "C") ||
          (resIdx < n - 1 && ssArr[resIdx + 1] !== "C");
        if (nearHE) B.lerp(targetB, 0.35);
      }
    } else {
      B = smoothW[idx0].clone().lerp(smoothW[idx0 + 1], frac);
      B.addScaledVector(T, -B.dot(T));
      if (B.lengthSq() < 1e-6) {
        B = prevB ? prevB.clone().addScaledVector(T, -prevB.dot(T)) : new THREE.Vector3(0, 1, 0);
      }
      B.normalize();
      if (prevB && B.dot(prevB) < 0) B.negate();
    }
    B.addScaledVector(T, -B.dot(T)).normalize();
    const N = new THREE.Vector3().crossVectors(T, B).normalize();

    prevT = T;
    prevB = B;

    // Cross-section profile (halfWidth rx along B, halfThickness ry along N, superellipse exp)
    // Exact Mol* sculptural proportions in Angstroms
    let rx = 0.27;
    let ry = 0.27;
    let exp = 1.0; // 1.0 = circle, < 0.6 = crisp rounded-edge flat ribbon

    if (ss === "H") {
      // Smooth ramp-in / ramp-out at helix boundaries
      let hStart = resIdx;
      while (hStart > 0 && ssArr[hStart - 1] === "H") hStart--;
      let hEnd = resIdx;
      while (hEnd < n - 1 && ssArr[hEnd + 1] === "H") hEnd++;
      const fIn = smoothstep(hStart - 0.45, hStart + 0.15, uRes);
      const fOut = 1.0 - smoothstep(hEnd - 0.15, hEnd + 0.45, uRes);
      const blend = Math.min(fIn, fOut);
      rx = 0.27 + (1.16 - 0.27) * blend;
      ry = 0.27 + (0.22 - 0.27) * blend;
      exp = 1.0 + (0.52 - 1.0) * blend;
    } else if (ss === "E") {
      // Find containing sheet run for crisp beveled 3D arrow!
      let run = null;
      for (const r of sheetRuns) {
        if (resIdx >= r.start && resIdx <= r.end) { run = r; break; }
      }
      if (run) {
        const fIn = smoothstep(run.start - 0.40, run.start + 0.12, uRes);
        const arrowStart = run.end - 0.92;
        const arrowEnd = run.end + 0.32;
        if (uRes >= arrowStart) {
          // Sharp arrow shoulder flare (1.72x) tapering linearly to crisp 3D point!
          const uA = Math.max(0, Math.min(1, (uRes - arrowStart) / Math.max(0.1, arrowEnd - arrowStart)));
          const flare = uA < 0.08 ? (1.02 + (1.74 - 1.02) * (uA / 0.08)) : (1.74 * (1 - (uA - 0.08) / 0.92) + 0.24 * ((uA - 0.08) / 0.92));
          rx = Math.max(0.24, flare);
          ry = 0.20 + 0.04 * uA;
          exp = 0.42 + 0.35 * uA;
        } else {
          rx = 0.27 + (1.02 - 0.27) * fIn;
          ry = 0.27 + (0.20 - 0.27) * fIn;
          exp = 1.0 + (0.42 - 1.0) * fIn;
        }
      } else {
        rx = 0.96;
        ry = 0.20;
        exp = 0.45;
      }
    }

    const col = residueColor(resIdx, n, ss, plddtArr[resIdx], colorMode, theme, solidHex);
    if (hoverResIdx === resIdx) {
      col.lerp(new THREE.Color(0xffffff), theme === "dark" ? 0.38 : 0.0);
      if (theme !== "dark") col.setHex(0x1f6feb);
    }

    samples.push({ pos, T, B, N, rx, ry, exp, resIdx, ss, col });
  }

  // Step 4: Precompute sparse backbone points for fast 3D cavity ambient occlusion
  const aoStride = Math.max(1, Math.floor(subPerRes / 2));
  const aoPts = [];
  for (let s = 0; s < samples.length; s += aoStride) {
    aoPts.push({ p: samples[s].pos, r: samples[s].resIdx });
  }

  // Step 5: Extrude watertight 16-sided superellipse tube + hemispherical end caps
  const ringSegs = 16;
  const positions = [];
  const colors = [];
  const indices = [];
  const sampleResIdx = []; // maps vertex -> residue index for raycast picking!

  const ringAngles = [];
  for (let m = 0; m < ringSegs; m++) {
    ringAngles.push((m / ringSegs) * Math.PI * 2);
  }

  const tmpV = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const tmpDiff = new THREE.Vector3();

  for (let s = 0; s < samples.length; s++) {
    const sm = samples[s];
    const { pos, B, N, rx, ry, exp, col, resIdx } = sm;

    for (let m = 0; m < ringSegs; m++) {
      const th = ringAngles[m];
      const ct = Math.cos(th);
      const st = Math.sin(th);
      const cs = Math.sign(ct) * Math.pow(Math.abs(ct), exp);
      const sn = Math.sign(st) * Math.pow(Math.abs(st), exp);

      tmpV.copy(pos).addScaledVector(B, rx * cs).addScaledVector(N, ry * sn);
      // Approximate outward ring normal for cavity AO hemisphere test
      tmpN.set(0, 0, 0).addScaledVector(B, cs / Math.max(0.15, rx)).addScaledVector(N, sn / Math.max(0.15, ry)).normalize();

      // Real 3D Cavity Ambient Occlusion (sculpted Mol* inner-helix & pocket shadowing!)
      let occ = 0.0;
      for (let q = 0; q < aoPts.length; q++) {
        const ap = aoPts[q];
        if (Math.abs(ap.r - resIdx) < 2) continue;
        tmpDiff.subVectors(ap.p, tmpV);
        const d2 = tmpDiff.lengthSq();
        if (d2 > 82.0 || d2 < 0.4) continue;
        const d = Math.sqrt(d2);
        const cosH = tmpDiff.dot(tmpN) / d;
        if (cosH > 0.05) {
          occ += (cosH * (1.0 - d / 9.1)) * 0.24;
        }
      }
      const ao = Math.max(0.54, Math.min(1.0, 1.0 - Math.min(0.46, occ)));

      positions.push(tmpV.x, tmpV.y, tmpV.z);
      colors.push(col.r * ao, col.g * ao, col.b * ao);
      sampleResIdx.push(resIdx);
    }
  }

  // Connect consecutive rings
  for (let s = 0; s < samples.length - 1; s++) {
    const row0 = s * ringSegs;
    const row1 = (s + 1) * ringSegs;
    for (let m = 0; m < ringSegs; m++) {
      const mNext = (m + 1) % ringSegs;
      const a = row0 + m;
      const b = row1 + m;
      const c = row1 + mNext;
      const d = row0 + mNext;
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  // Smooth end caps (N-terminus and C-terminus)
  const addCap = (sIdx, flip) => {
    const sm = samples[sIdx];
    const tipPos = sm.pos.clone().addScaledVector(sm.T, flip ? -0.18 : 0.18);
    const centerVert = positions.length / 3;
    positions.push(tipPos.x, tipPos.y, tipPos.z);
    colors.push(sm.col.r * 0.92, sm.col.g * 0.92, sm.col.b * 0.92);
    sampleResIdx.push(sm.resIdx);
    const ringStart = sIdx * ringSegs;
    for (let m = 0; m < ringSegs; m++) {
      const mNext = (m + 1) % ringSegs;
      if (flip) {
        indices.push(centerVert, ringStart + mNext, ringStart + m);
      } else {
        indices.push(centerVert, ringStart + m, ringStart + mNext);
      }
    }
  };
  addCap(0, true);
  addCap(samples.length - 1, false);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();

  return { geometry: geo, sampleResIdx, center };
}

/**
 * Build realistic 3D all-atom heavy molecular graph from backend backbone (or CA fallback).
 */
function buildAllAtomGraph(coords, backbone, seq, sidechainOnly = false) {
  const atoms = [];
  const bonds = [];
  const n = coords.length;
  if (!n) return { atoms, bonds };

  const hasBB = backbone && backbone.length === n;
  const cx = coords.reduce((a, p) => a + p[0], 0) / n;
  const cy = coords.reduce((a, p) => a + p[1], 0) / n;
  const cz = coords.reduce((a, p) => a + p[2], 0) / n;
  const shift = p => [p[0] - cx, p[1] - cy, p[2] - cz];

  const addAtom = (pos, el, resIdx) => {
    const idx = atoms.length;
    atoms.push({ x: pos[0], y: pos[1], z: pos[2], el, resIdx });
    return idx;
  };
  const addBond = (i, j) => bonds.push([i, j]);

  const addV = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
  const normV = v => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const crossV = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];

  let prevC = -1;
  for (let i = 0; i < n; i++) {
    const code = seq[i] || "A";
    const ca = shift(hasBB ? backbone[i].CA : coords[i]);
    let posN, posC, posO, posCB, dirS, tang;

    if (hasBB) {
      posN = shift(backbone[i].N);
      posC = shift(backbone[i].C);
      posO = shift(backbone[i].O);
      posCB = shift(backbone[i].CB);
      tang = normV([posC[0] - posN[0], posC[1] - posN[1], posC[2] - posN[2]]);
      const cbVec = [posCB[0] - ca[0], posCB[1] - ca[1], posCB[2] - ca[2]];
      dirS = Math.hypot(...cbVec) > 0.2 ? normV(cbVec) : normV(crossV(tang, [0, 1, 0]));
    } else {
      const prev = i > 0 ? shift(coords[i - 1]) : addV(ca, [-1, 0, 0]);
      const next = i < n - 1 ? shift(coords[i + 1]) : addV(ca, [1, 0, 0]);
      tang = normV([next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]]);
      const up = i % 2 === 0 ? [0, 1, 0.3] : [0, -0.7, 0.7];
      let perp = crossV(tang, up);
      if (Math.hypot(...perp) < 1e-4) perp = crossV(tang, [1, 0, 0]);
      dirS = normV(perp);
      posN = addV(ca, tang, -1.35);
      posC = addV(ca, tang, 1.35);
      posO = addV(posC, normV(crossV(tang, dirS)), 1.2);
      posCB = addV(ca, dirS, 1.52);
    }

    const idxCA = addAtom(ca, "C", i);
    if (!sidechainOnly) {
      const idxN = addAtom(posN, "N", i);
      const idxC = addAtom(posC, "C", i);
      const idxO = addAtom(posO, "O", i);
      addBond(idxN, idxCA);
      addBond(idxCA, idxC);
      addBond(idxC, idxO);
      if (prevC !== -1) addBond(prevC, idxN);
      prevC = idxC;
      if (hasBB && backbone[i].H) {
        const idxH = addAtom(shift(backbone[i].H), "H", i);
        addBond(idxN, idxH);
      }
    }

    // Side-chain heavy atoms branching from CA -> CB
    if (code === "G") continue;
    const idxCB = addAtom(posCB, "C", i);
    addBond(idxCA, idxCB);

    const sidePerp = normV(crossV(dirS, tang));
    if (code === "A") continue;

    if (code === "S") {
      addBond(idxCB, addAtom(addV(addV(posCB, dirS, 1.15), tang, 0.75), "O", i));
    } else if (code === "C") {
      addBond(idxCB, addAtom(addV(posCB, dirS, 1.55), "S", i));
    } else if (code === "T") {
      addBond(idxCB, addAtom(addV(addV(posCB, dirS, 1.05), tang, 0.85), "O", i));
      addBond(idxCB, addAtom(addV(addV(posCB, dirS, 1.05), tang, -0.85), "C", i));
    } else if (code === "V") {
      addBond(idxCB, addAtom(addV(addV(posCB, dirS, 1.05), tang, 0.90), "C", i));
      addBond(idxCB, addAtom(addV(addV(posCB, dirS, 1.05), tang, -0.90), "C", i));
    } else if (code === "L" || code === "I") {
      const cg = addV(posCB, dirS, 1.35);
      const iCG = addAtom(cg, "C", i);
      addBond(idxCB, iCG);
      addBond(iCG, addAtom(addV(addV(cg, dirS, 1.0), tang, 0.85), "C", i));
      addBond(iCG, addAtom(addV(addV(cg, dirS, 1.0), tang, -0.85), "C", i));
    } else if (code === "M") {
      const cg = addV(posCB, dirS, 1.32);
      const sd = addV(cg, dirS, 1.50);
      const ce = addV(addV(sd, dirS, 1.05), tang, 0.90);
      const iCG = addAtom(cg, "C", i), iSD = addAtom(sd, "S", i);
      addBond(idxCB, iCG); addBond(iCG, iSD); addBond(iSD, addAtom(ce, "C", i));
    } else if (code === "F" || code === "Y" || code === "W") {
      const r0 = addV(posCB, dirS, 1.35);
      const ring = [
        r0,
        addV(addV(r0, dirS, 0.65), sidePerp, 1.12),
        addV(addV(r0, dirS, 1.95), sidePerp, 1.12),
        addV(r0, dirS, 2.60),
        addV(addV(r0, dirS, 1.95), sidePerp, -1.12),
        addV(addV(r0, dirS, 0.65), sidePerp, -1.12),
      ];
      const rIdx = ring.map((pt, ri) => addAtom(pt, code === "W" && ri === 2 ? "N" : "C", i));
      addBond(idxCB, rIdx[0]);
      for (let ri = 0; ri < 6; ri++) addBond(rIdx[ri], rIdx[(ri + 1) % 6]);
      if (code === "Y") {
        addBond(rIdx[3], addAtom(addV(ring[3], dirS, 1.25), "O", i));
      }
    } else if (code === "D" || code === "E") {
      const cg = addV(posCB, dirS, code === "E" ? 2.15 : 1.35);
      const iCG = addAtom(cg, "C", i);
      addBond(idxCB, iCG);
      addBond(iCG, addAtom(addV(addV(cg, dirS, 0.95), tang, 0.85), "O", i));
      addBond(iCG, addAtom(addV(addV(cg, dirS, 0.95), tang, -0.85), "O", i));
    } else if (code === "N" || code === "Q") {
      const cg = addV(posCB, dirS, code === "Q" ? 2.15 : 1.35);
      const iCG = addAtom(cg, "C", i);
      addBond(idxCB, iCG);
      addBond(iCG, addAtom(addV(addV(cg, dirS, 0.95), tang, 0.85), "O", i));
      addBond(iCG, addAtom(addV(addV(cg, dirS, 0.95), tang, -0.85), "N", i));
    } else if (code === "K" || code === "R" || code === "H") {
      const cg = addV(posCB, dirS, 1.35);
      const cd = addV(cg, dirS, 1.35);
      const iCG = addAtom(cg, "C", i), iCD = addAtom(cd, "C", i);
      addBond(idxCB, iCG); addBond(iCG, iCD);
      addBond(iCD, addAtom(addV(cd, dirS, 1.32), "N", i));
    } else if (code === "P") {
      const cg = addV(addV(posCB, dirS, 0.85), tang, -0.85);
      const iCG = addAtom(cg, "C", i);
      addBond(idxCB, iCG);
    }
  }
  return { atoms, bonds };
}

/**
 * Kabsch optimal 3D rigid-body alignment (aligns mobile coords & backbone onto ref coords).
 * Uses quaternion Horn/Jacobi eigen-solver for exact, zero-dependency 3D superposition.
 */
export function alignStructureToRef(refCoords, mobCoords, mobBackbone) {
  const n = Math.min(refCoords.length, mobCoords.length);
  if (n < 3) return { coords: mobCoords, backbone: mobBackbone, rmsd: 0 };

  const meanOf = (arr) => {
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < n; i++) { x += arr[i][0]; y += arr[i][1]; z += arr[i][2]; }
    return [x / n, y / n, z / n];
  };
  const rc = meanOf(refCoords);
  const mc = meanOf(mobCoords);

  // Build 3x3 cross-covariance S = sum_i (m_i * r_i^T)
  let sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
  for (let i = 0; i < n; i++) {
    const mx = mobCoords[i][0] - mc[0], my = mobCoords[i][1] - mc[1], mz = mobCoords[i][2] - mc[2];
    const rx = refCoords[i][0] - rc[0], ry = refCoords[i][1] - rc[1], rz = refCoords[i][2] - rc[2];
    sxx += mx * rx; sxy += mx * ry; sxz += mx * rz;
    syx += my * rx; syy += my * ry; syz += my * rz;
    szx += mz * rx; szy += mz * ry; szz += mz * rz;
  }

  // Horn's 4x4 symmetric Davenport N-matrix (largest eigenvector = optimal unit quaternion!)
  const N = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];

  // Jacobi diagonalization of 4x4 symmetric matrix N
  const V = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  for (let iter = 0; iter < 32; iter++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const a = Math.abs(N[i][j]);
        if (a > maxOff) { maxOff = a; p = i; q = j; }
      }
    }
    if (maxOff < 1e-10) break;
    const app = N[p][p], aqq = N[q][q], apq = N[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    N[p][p] = app - t * apq;
    N[q][q] = aqq + t * apq;
    N[p][q] = N[q][p] = 0;
    for (let r = 0; r < 4; r++) {
      if (r === p || r === q) continue;
      const arp = N[r][p], arq = N[r][q];
      N[r][p] = N[p][r] = c * arp - s * arq;
      N[r][q] = N[q][r] = s * arp + c * arq;
    }
    for (let r = 0; r < 4; r++) {
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  let bestCol = 0;
  for (let j = 1; j < 4; j++) if (N[j][j] > N[bestCol][bestCol]) bestCol = j;
  const qw = V[0][bestCol], qx = V[1][bestCol], qy = V[2][bestCol], qz = V[3][bestCol];
  const quat = new THREE.Quaternion(qx, qy, qz, qw).normalize();
  const rotMat = new THREE.Matrix4().makeRotationFromQuaternion(quat);
  const e = rotMat.elements;

  const xform = (pt) => {
    const dx = pt[0] - mc[0], dy = pt[1] - mc[1], dz = pt[2] - mc[2];
    return [
      e[0] * dx + e[4] * dy + e[8] * dz + rc[0],
      e[1] * dx + e[5] * dy + e[9] * dz + rc[1],
      e[2] * dx + e[6] * dy + e[10] * dz + rc[2],
    ];
  };

  const alignedCoords = mobCoords.map(xform);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const dx = alignedCoords[i][0] - refCoords[i][0];
    const dy = alignedCoords[i][1] - refCoords[i][1];
    const dz = alignedCoords[i][2] - refCoords[i][2];
    sumSq += dx * dx + dy * dy + dz * dz;
  }
  const rmsd = Math.sqrt(sumSq / n);

  const alignedBB = mobBackbone
    ? mobBackbone.map(res => ({
        ...res,
        N: res.N ? xform(res.N) : null,
        CA: res.CA ? xform(res.CA) : null,
        C: res.C ? xform(res.C) : null,
        O: res.O ? xform(res.O) : null,
        CB: res.CB ? xform(res.CB) : null,
        SC: res.SC ? xform(res.SC) : null,
        H: res.H ? xform(res.H) : null,
      }))
    : null;

  return { coords: alignedCoords, backbone: alignedBB, rmsd };
}

export class ProteinViewer3D {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.callbacks = callbacks; // { onHover(resIdx, clientX, clientY), onCameraChange(yaw, pitch) }

    this.theme = "light";
    this.showGrid = true;
    this.colorMode = "rainbow";
    this.viewStyle = "ribbon";
    this.showHBonds = false;
    this.showDisulfides = false;
    this.sidebarOffsetPx = 0;

    // Camera spherical orbit state (ZERO autozoom when orbiting!)
    this.yaw = 0.55;
    this.pitch = 0.28;
    this.targetYaw = 0.55;
    this.targetPitch = 0.28;
    this.distance = 32;
    this.targetDistance = 32;
    this.panTarget = new THREE.Vector3(0, 0, 0);
    this.targetPan = new THREE.Vector3(0, 0, 0);

    this.proteinRadius = 10;
    this.currentData = null; // { coords, backbone, seq, hbonds }
    this.compareItems = null; // [{ coords, backbone, seq, colorHex, isPrimary, rankIdx }]
    this.compareMeshes = []; // [{ mesh, rankIdx, isPrimary, baseOpacity }]
    this.hoveredCompareIdx = null;
    this.hoverResIdx = null;
    this.cartoonSampleResIdx = [];
    this.atomMeta = [];

    this._initScene();
    this._initInput();
    this._startLoop();
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf7f8fa);

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 1000);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.container.appendChild(this.renderer.domElement);

    // Camera-attached 3-point + rim molecular studio lighting rig (always crisp from any angle!)
    this.hemiLight = new THREE.HemisphereLight(0xf2f6ff, 0x2c3240, 0.62);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xffffff, 1.38);
    this.keyLight.position.set(-14, 22, 20);
    this.camera.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight(0xcfe0ff, 0.45);
    this.fillLight.position.set(18, -10, 12);
    this.camera.add(this.fillLight);

    this.rimLight = new THREE.DirectionalLight(0xeef5ff, 0.68);
    this.rimLight.position.set(10, 14, -22);
    this.camera.add(this.rimLight);

    this.scene.add(this.camera);

    // Root container for protein meshes
    this.proteinGroup = new THREE.Group();
    this.scene.add(this.proteinGroup);

    // Subtle 3D spatial reference floor grid so up/down/tilt is ALWAYS immediately readable!
    this.gridGroup = new THREE.Group();
    this.scene.add(this.gridGroup);
    this._rebuildFloorGrid(12);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.cartoonMesh = null;
    this.atomSphereMesh = null;

    this.setTheme("light");
  }

  _rebuildFloorGrid(radius) {
    while (this.gridGroup.children.length) {
      const ch = this.gridGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const size = Math.max(24, Math.ceil(radius * 3.4));
    const divs = Math.min(28, Math.max(12, Math.round(size / 2)));
    const isDark = this.theme === "dark";
    const cCenter = isDark ? 0x394150 : 0xc5cdd8;
    const cGrid = isDark ? 0x222732 : 0xe3e7ee;

    const grid = new THREE.GridHelper(size, divs, cCenter, cGrid);
    grid.material.transparent = true;
    grid.material.opacity = isDark ? 0.34 : 0.55;
    grid.position.y = -Math.max(5.5, radius * 0.92 + 2.4);
    this.gridGroup.add(grid);

    // Subtle circular ring & north/front compass tick on the floor plane
    const ringGeo = new THREE.RingGeometry(radius * 1.18, radius * 1.21, 64);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: isDark ? 0x454f62 : 0xbcc5d4,
      transparent: true,
      opacity: isDark ? 0.25 : 0.38,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.y = grid.position.y + 0.01;
    this.gridGroup.add(ring);

    this.gridGroup.visible = this.showGrid;
  }

  setTheme(theme) {
    this.theme = theme;
    const isDark = theme === "dark";
    this.scene.background = new THREE.Color(isDark ? 0x111317 : 0xf7f8fa);
    this.hemiLight.color.setHex(isDark ? 0xeef3ff : 0xffffff);
    this.hemiLight.groundColor.setHex(isDark ? 0x181b22 : 0xd5dce6);
    this.hemiLight.intensity = isDark ? 0.58 : 0.72;
    this.keyLight.intensity = isDark ? 1.48 : 1.32;
    this.rimLight.intensity = isDark ? 0.82 : 0.58;
    this._rebuildFloorGrid(this.proteinRadius);
    if (this.currentData) this._rebuildMeshes();
  }

  setShowGrid(flag) {
    this.showGrid = flag;
    this.gridGroup.visible = flag;
  }

  setSidebarOffset(px) {
    this.sidebarOffsetPx = px;
    this._updateCameraProjection();
  }

  setVisible(flag) {
    this.renderer.domElement.style.display = flag ? "block" : "none";
  }

  resize() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this._updateCameraProjection();
    this.renderer.setSize(w, h);
  }

  _updateCameraProjection() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    // Shift camera frustum slightly left when right sidebar is open so protein centers in free canvas!
    if (this.sidebarOffsetPx > 0) {
      this.camera.setViewOffset(w, h, this.sidebarOffsetPx * 0.5, 22, w, h);
    } else {
      this.camera.setViewOffset(w, h, 0, 22, w, h);
    }
    this.camera.updateProjectionMatrix();
  }

  setViewPreset(view) {
    if (view === "front") {
      this.targetYaw = 0;
      this.targetPitch = 0.04;
    } else if (view === "back") {
      this.targetYaw = Math.PI;
      this.targetPitch = 0.04;
    } else if (view === "top") {
      this.targetYaw = 0;
      this.targetPitch = 1.48;
    } else if (view === "bottom") {
      this.targetYaw = 0;
      this.targetPitch = -1.48;
    } else if (view === "side" || view === "right") {
      this.targetYaw = Math.PI * 0.5;
      this.targetPitch = 0.04;
    } else if (view === "left") {
      this.targetYaw = -Math.PI * 0.5;
      this.targetPitch = 0.04;
    } else if (view === "fit") {
      this.targetYaw = 0.55;
      this.targetPitch = 0.28;
      this.fitCamera(true);
    }
  }

  /**
   * Bounding-sphere camera framing (called on new fold or Fit button).
   * Orbiting does not alter distance or zoom.
   */
  fitCamera(smooth = true) {
    const r = Math.max(3.8, this.proteinRadius);
    const fovRad = (this.camera.fov * Math.PI) / 180;
    const aspect = this.camera.aspect || 1.6;
    const halfFovH = Math.atan(Math.tan(fovRad * 0.5) * Math.min(1.0, aspect));
    const dist = (r / Math.sin(Math.min(fovRad * 0.5, halfFovH))) * 1.42;
    this.targetDistance = Math.max(10, Math.min(180, dist));
    this.targetPan.set(0, 0, 0);
    if (!smooth) {
      this.distance = this.targetDistance;
      this.panTarget.copy(this.targetPan);
      this.yaw = this.targetYaw;
      this.pitch = this.targetPitch;
    }
  }

  setProtein(data, opts = {}) {
    const { fit = false, viewStyle, colorMode, showHBonds, showDisulfides } = opts;
    if (viewStyle !== undefined) this.viewStyle = viewStyle;
    if (colorMode !== undefined) this.colorMode = colorMode;
    if (showHBonds !== undefined) this.showHBonds = showHBonds;
    if (showDisulfides !== undefined) this.showDisulfides = showDisulfides;

    this.compareItems = null;
    this.currentData = data;
    this._rebuildMeshes();
    if (fit) {
      this.fitCamera(false);
    }
  }

  /**
   * Render multiple Kabsch-aligned 3D ribbons simultaneously to compare algorithms directly in 3D.
   * items: [{ coords, backbone, seq, colorHex, isPrimary }]
   */
  setCompareRibbons(items, opts = {}) {
    const { fit = false } = opts;
    this.compareItems = items && items.length ? items : null;
    this.currentData = this.compareItems ? this.compareItems[0] : null;
    this._rebuildMeshes();
    if (fit) {
      this.fitCamera(false);
    }
  }

  updateDisplayOptions({ viewStyle, colorMode, showHBonds, showDisulfides }) {
    if (viewStyle !== undefined) this.viewStyle = viewStyle;
    if (colorMode !== undefined) this.colorMode = colorMode;
    if (showHBonds !== undefined) this.showHBonds = showHBonds;
    if (showDisulfides !== undefined) this.showDisulfides = showDisulfides;
    if (this.currentData) this._rebuildMeshes();
  }

  setHoverResidue(resIdx) {
    if (this.hoverResIdx === resIdx) return;
    this.hoverResIdx = resIdx;
    if (this.currentData) this._rebuildMeshes();
  }

  setHoveredCompareRibbon(rankIdx) {
    if (this.hoveredCompareIdx === rankIdx) return;
    this.hoveredCompareIdx = rankIdx;
    for (const entry of this.compareMeshes) {
      const mat = entry.mesh.material;
      if (rankIdx === null) {
        mat.transparent = !entry.isPrimary;
        mat.opacity = entry.baseOpacity;
        mat.depthWrite = entry.isPrimary;
      } else if (entry.rankIdx === rankIdx) {
        mat.transparent = false;
        mat.opacity = 1.0;
        mat.depthWrite = true;
      } else {
        mat.transparent = true;
        mat.opacity = 0.14;
        mat.depthWrite = false;
      }
      mat.needsUpdate = true;
    }
  }

  clearProtein() {
    this.currentData = null;
    this.compareItems = null;
    this.compareMeshes = [];
    this.hoveredCompareIdx = null;
    this._clearGroup(this.proteinGroup);
    this.cartoonMesh = null;
    this.atomSphereMesh = null;
  }

  _clearGroup(grp) {
    while (grp.children.length) {
      const ch = grp.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) {
        if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
        else ch.material.dispose();
      }
    }
  }

  _rebuildMeshes() {
    this._clearGroup(this.proteinGroup);
    this.cartoonMesh = null;
    this.atomSphereMesh = null;
    this.cartoonSampleResIdx = [];
    this.atomMeta = [];
    this.compareMeshes = [];
    this.hoveredCompareIdx = null;

    // Multi-Algorithm 3D Ribbon Comparison Mode!
    if (this.compareItems && this.compareItems.length) {
      const ref = this.compareItems[0];
      const refCoords = ref.coords;
      const n = refCoords.length;
      let cx = 0, cy = 0, cz = 0;
      for (const p of refCoords) { cx += p[0]; cy += p[1]; cz += p[2]; }
      cx /= n; cy /= n; cz /= n;

      let maxR = 3.2;
      for (const item of this.compareItems) {
        for (const p of item.coords) {
          const r = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
          if (r > maxR) maxR = r;
        }
      }
      this.proteinRadius = maxR + 2.4;
      this._rebuildFloorGrid(this.proteinRadius);

      for (const item of this.compareItems) {
        if (!item.coords || item.coords.length < 2) continue;
        // Shift each item by the SHARED reference centroid so Kabsch superposition stays locked!
        const shiftedCoords = item.coords.map(p => [p[0] - cx, p[1] - cy, p[2] - cz]);
        const built = buildMolstarCartoonGeometry(
          shiftedCoords,
          item.backbone,
          item.seq,
          this.colorMode,
          this.theme,
          item.isPrimary ? this.hoverResIdx : null,
          item.colorHex
        );
        if (!built) continue;
        // Restore shared frame offset (buildMolstarCartoonGeometry centers each mesh internally)
        built.geometry.translate(built.center.x, built.center.y, built.center.z);
        const baseOpacity = item.isPrimary ? 1.0 : 0.72;
        const mat = new THREE.MeshPhysicalMaterial({
          vertexColors: true,
          roughness: 0.42,
          metalness: 0.04,
          clearcoat: 0.14,
          clearcoatRoughness: 0.45,
          transparent: !item.isPrimary,
          opacity: baseOpacity,
          depthWrite: item.isPrimary,
        });
        const mesh = new THREE.Mesh(built.geometry, mat);
        mesh.userData.compareRankIdx = item.rankIdx;
        mesh.userData.sampleResIdx = built.sampleResIdx;
        if (item.isPrimary) {
          this.cartoonMesh = mesh;
          this.cartoonSampleResIdx = built.sampleResIdx;
        }
        this.compareMeshes.push({ mesh, rankIdx: item.rankIdx, isPrimary: item.isPrimary, baseOpacity });
        this.proteinGroup.add(mesh);
      }
      return;
    }

    const data = this.currentData;
    if (!data || !data.coords || !data.coords.length) return;

    const { coords, backbone, seq, hbonds } = data;
    const n = coords.length;

    // Compute rotation-invariant 3D bounding radius once
    let cx = 0, cy = 0, cz = 0;
    for (const p of coords) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= n; cy /= n; cz /= n;
    let maxR = 3.2;
    for (const p of coords) {
      const r = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
      if (r > maxR) maxR = r;
    }
    this.proteinRadius = maxR + 2.2;
    this._rebuildFloorGrid(this.proteinRadius);

    // 1. Sculpted Mol* 3D Cartoon (for "ribbon" and "combo" when n >= 2)
    if ((this.viewStyle === "ribbon" || this.viewStyle === "combo") && n >= 2) {
      const built = buildMolstarCartoonGeometry(coords, backbone, seq, this.colorMode, this.theme, this.hoverResIdx);
      if (built) {
        const mat = new THREE.MeshPhysicalMaterial({
          vertexColors: true,
          roughness: this.theme === "dark" ? 0.44 : 0.42,
          metalness: 0.04,
          clearcoat: 0.14,
          clearcoatRoughness: 0.45,
          transparent: this.viewStyle === "combo",
          opacity: this.viewStyle === "combo" ? 0.88 : 1.0,
        });
        this.cartoonMesh = new THREE.Mesh(built.geometry, mat);
        this.cartoonSampleResIdx = built.sampleResIdx;
        this.proteinGroup.add(this.cartoonMesh);
      }
    }

    // 2. High-Craft 3D Instanced Ball-and-Stick ("atoms", "combo", or 1-residue preview)
    if (this.viewStyle === "atoms" || this.viewStyle === "combo" || n === 1) {
      const sidechainOnly = this.viewStyle === "combo" && n >= 2;
      const { atoms, bonds } = buildAllAtomGraph(coords, backbone, seq, sidechainOnly);
      this.atomMeta = atoms;

      if (atoms.length > 0) {
        const spGeo = new THREE.SphereGeometry(1, 18, 14);
        const spMat = new THREE.MeshPhysicalMaterial({
          roughness: 0.28,
          metalness: 0.06,
          clearcoat: 0.28,
        });
        const spMesh = new THREE.InstancedMesh(spGeo, spMat, atoms.length);
        const dummy = new THREE.Object3D();
        const col = new THREE.Color();
        const scaleF = sidechainOnly ? 0.72 : 1.0;

        for (let i = 0; i < atoms.length; i++) {
          const a = atoms[i];
          const rad = (CPK_RAD[a.el] || 0.32) * scaleF * (a.resIdx === this.hoverResIdx ? 1.25 : 1.0);
          dummy.position.set(a.x, a.y, a.z);
          dummy.scale.setScalar(rad);
          dummy.updateMatrix();
          spMesh.setMatrixAt(i, dummy.matrix);
          col.setHex(CPK_HEX[a.el] || 0x444444);
          if (a.resIdx === this.hoverResIdx) col.lerp(new THREE.Color(0x38bdf8), 0.45);
          spMesh.setColorAt(i, col);
        }
        spMesh.instanceMatrix.needsUpdate = true;
        if (spMesh.instanceColor) spMesh.instanceColor.needsUpdate = true;
        this.atomSphereMesh = spMesh;
        this.proteinGroup.add(spMesh);
      }

      if (bonds.length > 0) {
        const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 10);
        const cylMat = new THREE.MeshStandardMaterial({
          color: this.theme === "dark" ? 0x9aa3b2 : 0xb5bcc7,
          roughness: 0.42,
          metalness: 0.08,
        });
        const cylMesh = new THREE.InstancedMesh(cylGeo, cylMat, bonds.length);
        const dummy = new THREE.Object3D();
        const up = new THREE.Vector3(0, 1, 0);
        const pA = new THREE.Vector3(), pB = new THREE.Vector3(), dir = new THREE.Vector3(), mid = new THREE.Vector3();
        const quat = new THREE.Quaternion();
        const bRad = sidechainOnly ? 0.11 : 0.13;

        for (let k = 0; k < bonds.length; k++) {
          const [i, j] = bonds[k];
          const a = atoms[i], b = atoms[j];
          pA.set(a.x, a.y, a.z);
          pB.set(b.x, b.y, b.z);
          dir.subVectors(pB, pA);
          const len = dir.length();
          if (len < 1e-4) continue;
          mid.addVectors(pA, pB).multiplyScalar(0.5);
          quat.setFromUnitVectors(up, dir.normalize());
          dummy.position.copy(mid);
          dummy.quaternion.copy(quat);
          dummy.scale.set(bRad, len, bRad);
          dummy.updateMatrix();
          cylMesh.setMatrixAt(k, dummy.matrix);
        }
        cylMesh.instanceMatrix.needsUpdate = true;
        this.proteinGroup.add(cylMesh);
      }
    }

    // 3. 3D Backbone Hydrogen-Bond Dashed Sticks
    if (this.showHBonds && hbonds && hbonds.length && backbone && backbone.length === n) {
      const dashPoints = [];
      for (const [i, j] of hbonds) {
        const pO = backbone[i]?.O;
        const pH = backbone[j]?.H;
        if (!pO || !pH) continue;
        const a = new THREE.Vector3(pO[0] - cx, pO[1] - cy, pO[2] - cz);
        const b = new THREE.Vector3(pH[0] - cx, pH[1] - cy, pH[2] - cz);
        // 4 dashed segments
        for (let d = 0; d < 4; d++) {
          const t0 = d * 0.26;
          const t1 = Math.min(1, t0 + 0.16);
          dashPoints.push([a.clone().lerp(b, t0), a.clone().lerp(b, t1)]);
        }
      }
      if (dashPoints.length) {
        const geo = new THREE.CylinderGeometry(0.065, 0.065, 1, 8);
        const mat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
        const mesh = new THREE.InstancedMesh(geo, mat, dashPoints.length);
        const dummy = new THREE.Object3D();
        const up = new THREE.Vector3(0, 1, 0);
        const dir = new THREE.Vector3(), mid = new THREE.Vector3(), quat = new THREE.Quaternion();
        dashPoints.forEach(([pA, pB], idx) => {
          dir.subVectors(pB, pA);
          const len = dir.length();
          mid.addVectors(pA, pB).multiplyScalar(0.5);
          quat.setFromUnitVectors(up, dir.normalize());
          dummy.position.copy(mid);
          dummy.quaternion.copy(quat);
          dummy.scale.set(1, len, 1);
          dummy.updateMatrix();
          mesh.setMatrixAt(idx, dummy.matrix);
        });
        mesh.instanceMatrix.needsUpdate = true;
        this.proteinGroup.add(mesh);
      }
    }

    // 4. 3D Golden Disulfide Bridges (Cys-Cys within 6.2 A)
    if (this.showDisulfides) {
      const cys = [];
      for (let i = 0; i < n; i++) if (seq[i] === "C") cys.push(i);
      const bridges = [];
      for (let a = 0; a < cys.length; a++) {
        for (let b = a + 1; b < cys.length; b++) {
          const i = cys[a], j = cys[b];
          if (j - i < 4) continue;
          const pA = backbone && backbone[i]?.CB ? backbone[i].CB : coords[i];
          const pB = backbone && backbone[j]?.CB ? backbone[j].CB : coords[j];
          const dist = Math.hypot(pA[0] - pB[0], pA[1] - pB[1], pA[2] - pB[2]);
          if (dist <= 6.2) {
            bridges.push([
              new THREE.Vector3(pA[0] - cx, pA[1] - cy, pA[2] - cz),
              new THREE.Vector3(pB[0] - cx, pB[1] - cy, pB[2] - cz),
            ]);
          }
        }
      }
      if (bridges.length) {
        const geo = new THREE.CylinderGeometry(0.14, 0.14, 1, 10);
        const mat = new THREE.MeshStandardMaterial({ color: 0xf0b429, roughness: 0.3, metalness: 0.25 });
        const mesh = new THREE.InstancedMesh(geo, mat, bridges.length);
        const dummy = new THREE.Object3D();
        const up = new THREE.Vector3(0, 1, 0);
        const dir = new THREE.Vector3(), mid = new THREE.Vector3(), quat = new THREE.Quaternion();
        bridges.forEach(([pA, pB], idx) => {
          dir.subVectors(pB, pA);
          const len = dir.length();
          mid.addVectors(pA, pB).multiplyScalar(0.5);
          quat.setFromUnitVectors(up, dir.normalize());
          dummy.position.copy(mid);
          dummy.quaternion.copy(quat);
          dummy.scale.set(1, len, 1);
          dummy.updateMatrix();
          mesh.setMatrixAt(idx, dummy.matrix);
        });
        mesh.instanceMatrix.needsUpdate = true;
        this.proteinGroup.add(mesh);
      }
    }
  }

  _initInput() {
    const dom = this.renderer.domElement;
    let dragging = false;
    let panning = false;
    let lastX = 0, lastY = 0;

    dom.addEventListener("contextmenu", e => e.preventDefault());
    dom.addEventListener("mousedown", e => {
      dragging = true;
      panning = e.shiftKey || e.button === 2 || e.button === 1;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.style.cursor = "grabbing";
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
      panning = false;
      dom.style.cursor = "grab";
    });
    window.addEventListener("mousemove", e => {
      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;

        if (panning) {
          // True screen-plane pan scaled cleanly by camera distance!
          const panSpeed = this.distance * 0.00145;
          const right = new THREE.Vector3();
          const up = new THREE.Vector3();
          this.camera.matrixWorld.extractBasis(right, up, new THREE.Vector3());
          this.targetPan.addScaledVector(right, -dx * panSpeed);
          this.targetPan.addScaledVector(up, dy * panSpeed);
        } else {
          this.targetYaw -= dx * 0.0075;
          this.targetPitch = Math.max(-1.50, Math.min(1.50, this.targetPitch + dy * 0.0075));
        }
        return;
      }

      if (e.target === dom && (this.currentData || this.compareMeshes.length)) {
        this._pickResidue(e.clientX, e.clientY);
      } else if (e.target !== dom) {
        if (this.hoveredCompareIdx !== null) {
          this.setHoveredCompareRibbon(null);
          if (this.callbacks.onCompareHover) this.callbacks.onCompareHover(null);
        }
        if (this.hoverResIdx !== null) {
          this.setHoverResidue(null);
          if (this.callbacks.onHover) this.callbacks.onHover(null, e.clientX, e.clientY);
        }
      }
    });

    dom.addEventListener("mouseleave", e => {
      if (dragging) return;
      if (this.hoveredCompareIdx !== null) {
        this.setHoveredCompareRibbon(null);
        if (this.callbacks.onCompareHover) this.callbacks.onCompareHover(null);
      }
      if (this.hoverResIdx !== null) this.setHoverResidue(null);
      if (this.callbacks.onHover) this.callbacks.onHover(null, e.clientX, e.clientY, null);
    });

    dom.addEventListener("wheel", e => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.11 : 0.90;
      this.targetDistance = Math.max(5.5, Math.min(240, this.targetDistance * factor));
    }, { passive: false });
  }

  _pickResidue(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);

    // In 3D Compare Mode: raycast across ALL compared ribbons so hovering focuses that ribbon!
    if (this.compareMeshes.length > 0) {
      const cmpTargets = this.compareMeshes.map(e => e.mesh);
      const hits = this.raycaster.intersectObjects(cmpTargets, false);
      if (hits.length > 0) {
        const h = hits[0];
        const rankIdx = h.object.userData.compareRankIdx;
        this.setHoveredCompareRibbon(rankIdx);
        if (this.callbacks.onCompareHover) this.callbacks.onCompareHover(rankIdx);
        const sIdx = h.face ? (h.object.userData.sampleResIdx?.[h.face.a] ?? null) : null;
        if (this.callbacks.onHover) this.callbacks.onHover(sIdx, clientX, clientY, rankIdx);
      } else {
        if (this.hoveredCompareIdx !== null) {
          this.setHoveredCompareRibbon(null);
          if (this.callbacks.onCompareHover) this.callbacks.onCompareHover(null);
        }
        if (this.callbacks.onHover) this.callbacks.onHover(null, clientX, clientY, null);
      }
      return;
    }

    const targets = [];
    if (this.cartoonMesh) targets.push(this.cartoonMesh);
    if (this.atomSphereMesh) targets.push(this.atomSphereMesh);
    if (!targets.length) return;

    const hits = this.raycaster.intersectObjects(targets, false);
    let hitRes = null;
    if (hits.length > 0) {
      const h = hits[0];
      if (h.object === this.cartoonMesh && h.face) {
        hitRes = this.cartoonSampleResIdx[h.face.a] ?? null;
      } else if (h.object === this.atomSphereMesh && h.instanceId != null) {
        hitRes = this.atomMeta[h.instanceId]?.resIdx ?? null;
      }
    }
    if (hitRes !== this.hoverResIdx) {
      this.setHoverResidue(hitRes);
    }
    if (this.callbacks.onHover) {
      this.callbacks.onHover(hitRes, clientX, clientY);
    }
  }

  _applyCamera() {
    // Smooth exponential damping for buttery navigation
    const k = 0.22;
    this.yaw += (this.targetYaw - this.yaw) * k;
    this.pitch += (this.targetPitch - this.pitch) * k;
    this.distance += (this.targetDistance - this.distance) * k;
    this.panTarget.lerp(this.targetPan, k);

    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);

    this.camera.position.set(
      this.panTarget.x + this.distance * cp * sy,
      this.panTarget.y + this.distance * sp,
      this.panTarget.z + this.distance * cp * cy
    );
    this.camera.lookAt(this.panTarget);

    if (this.callbacks.onCameraChange) {
      this.callbacks.onCameraChange(this.yaw, this.pitch);
    }
  }

  _startLoop() {
    const tick = () => {
      requestAnimationFrame(tick);
      if (this.renderer.domElement.style.display === "none") return;
      this._applyCamera();
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }
}
