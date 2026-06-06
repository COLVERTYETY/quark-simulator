// Identity / stable-structure classifier (spec §6, deferred until now). Pure
// read-only post-processing over a CPU copy of the matter buffer: it never
// mutates simulation state (spec "hard boundary"). Runs at a reduced rate off a
// throttled full readback.
//
// Pipeline: cluster quarks by proximity (uniform grid + union-find) -> classify
// each cluster (colorless test + charge) -> attach nearby electrons into atoms
// -> track clusters across samples for a stability flag -> emit per-particle
// label ids, cluster tags for the overlay, and population counts.

import { KIND } from "../state/constants";
import { LABEL, LABEL_INFO } from "../state/labels";
import { F, PARTICLE_FLOATS } from "../state/particle";

export interface ClassifierConfig {
  bondQuark: number; // quark-quark bonding distance
  atomRadius: number; // electron capture radius around a baryon
  colorEps: number; // |sum color| below this = colorless
  stableTime: number; // seconds a cluster must persist to count as stable
}

export const DEFAULT_CLASSIFIER: ClassifierConfig = {
  bondQuark: 2.6,
  atomRadius: 12,
  colorEps: 0.45,
  stableTime: 0.75,
};

export interface ClusterLabel {
  cx: number;
  cy: number;
  vx: number; // mean member velocity, so the overlay can track moving clusters
  vy: number;
  typeId: number;
  tag: string;
  stable: boolean;
}

export interface ClassifyResult {
  labels: Uint32Array<ArrayBuffer>; // typeId | (stable?1:0)<<8, per particle index
  clusters: ClusterLabel[];
  counts: Record<string, number>;
}

interface TrackedCluster {
  id: number;
  members: number[]; // sorted particle indices
  ageSamples: number;
}

export class Classifier {
  config: ClassifierConfig = { ...DEFAULT_CLASSIFIER };
  private prev: TrackedCluster[] = [];
  private nextId = 1;
  lastCounts: Record<string, number> = {};
  lastClusters: ClusterLabel[] = [];

  reset(): void {
    this.prev = [];
    this.nextId = 1;
    this.lastCounts = {};
    this.lastClusters = [];
  }

  /** Classify a packed matter buffer copy of `n` particles, sampled dt seconds apart. */
  classify(data: Float32Array, n: number, dtSample: number): ClassifyResult {
    const labels = new Uint32Array(n);
    const cfg = this.config;

    // Gather active matter into flat arrays for cache-friendly access.
    const idx: number[] = [];
    const px: number[] = [];
    const py: number[] = [];
    const vx: number[] = [];
    const vy: number[] = [];
    const cx: number[] = [];
    const cy: number[] = [];
    const q: number[] = [];
    const m: number[] = [];
    for (let i = 0; i < n; i++) {
      const o = i * PARTICLE_FLOATS;
      if (data[o + F.Kind] !== KIND.matter) continue;
      idx.push(i);
      px.push(data[o + F.PosX]);
      py.push(data[o + F.PosY]);
      vx.push(data[o + F.VelX]);
      vy.push(data[o + F.VelY]);
      cx.push(data[o + F.ColorX]);
      cy.push(data[o + F.ColorY]);
      q.push(data[o + F.Charge]);
      m.push(data[o + F.Mass]);
    }
    const k = idx.length;

    // Split quarks (massive) from electrons (light leptons).
    const isQuark = m.map((mass) => mass > 0.5);

    // Union-find over quarks within bondQuark via a uniform grid.
    const parent = new Int32Array(k);
    for (let i = 0; i < k; i++) parent[i] = i;
    const find = (a: number): number => {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    const union = (a: number, b: number) => {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) parent[ra] = rb;
    };

    const cell = Math.max(cfg.bondQuark, 0.5);
    const grid = new Map<string, number[]>();
    const key = (gx: number, gy: number) => `${gx},${gy}`;
    for (let i = 0; i < k; i++) {
      if (!isQuark[i]) continue;
      const gx = Math.floor(px[i] / cell);
      const gy = Math.floor(py[i] / cell);
      const kk = key(gx, gy);
      let list = grid.get(kk);
      if (!list) {
        list = [];
        grid.set(kk, list);
      }
      list.push(i);
    }
    const bond2 = cfg.bondQuark * cfg.bondQuark;
    for (let i = 0; i < k; i++) {
      if (!isQuark[i]) continue;
      const gx = Math.floor(px[i] / cell);
      const gy = Math.floor(py[i] / cell);
      for (let ox = -1; ox <= 1; ox++) {
        for (let oy = -1; oy <= 1; oy++) {
          const list = grid.get(key(gx + ox, gy + oy));
          if (!list) continue;
          for (const j of list) {
            if (j <= i || !isQuark[j]) continue;
            const dx = px[i] - px[j];
            const dy = py[i] - py[j];
            if (dx * dx + dy * dy < bond2) union(i, j);
          }
        }
      }
    }

    // Collect quark clusters by root.
    const clustersByRoot = new Map<number, number[]>();
    for (let i = 0; i < k; i++) {
      if (!isQuark[i]) continue;
      const r = find(i);
      let list = clustersByRoot.get(r);
      if (!list) {
        list = [];
        clustersByRoot.set(r, list);
      }
      list.push(i);
    }

    // Classify each quark cluster.
    interface QC {
      members: number[];
      cxw: number;
      cyw: number;
      typeId: number;
      charge: number;
    }
    const qcs: QC[] = [];
    for (const members of clustersByRoot.values()) {
      let sumColX = 0;
      let sumColY = 0;
      let charge = 0;
      let wx = 0;
      let wy = 0;
      for (const i of members) {
        sumColX += cx[i];
        sumColY += cy[i];
        charge += q[i];
        wx += px[i];
        wy += py[i];
      }
      const colorless = Math.hypot(sumColX, sumColY) < cfg.colorEps;
      const count = members.length;
      let typeId: number = LABEL.baryon;
      if (count === 1) typeId = LABEL.freeQuark;
      else if (count === 2) typeId = colorless ? LABEL.meson : LABEL.baryon;
      else if (count === 3 && colorless)
        typeId =
          Math.abs(charge - 1) < 0.34
            ? LABEL.proton
            : Math.abs(charge + 1) < 0.34
              ? LABEL.antiproton
              : Math.abs(charge) < 0.34
                ? LABEL.neutron
                : LABEL.baryon;
      else if (count >= 4 && colorless)
        // Nuclei are tagged by nucleon count: 2 nucleons (6 quarks) = deuteron,
        // 4 nucleons (12 quarks) = alpha, otherwise a generic nucleus.
        typeId = count === 6 ? LABEL.deuteron : count === 12 ? LABEL.alpha : LABEL.nucleus;
      else if (count >= 4) typeId = LABEL.baryon;
      qcs.push({ members, cxw: wx / count, cyw: wy / count, typeId, charge });
    }

    // Attach electrons to the nearest nucleus-like cluster within atomRadius.
    const NUCLEAR = new Set<number>([
      LABEL.proton,
      LABEL.antiproton,
      LABEL.neutron,
      LABEL.nucleus,
      LABEL.deuteron,
      LABEL.alpha,
    ]);
    const atomR2 = cfg.atomRadius * cfg.atomRadius;
    const electronOwner: number[] = new Array(k).fill(-1);
    const boundECharge: number[] = new Array(qcs.length).fill(0);
    const boundECount: number[] = new Array(qcs.length).fill(0);
    for (let i = 0; i < k; i++) {
      if (isQuark[i]) continue;
      let best = -1;
      let bestD = atomR2;
      for (let c = 0; c < qcs.length; c++) {
        if (!NUCLEAR.has(qcs[c].typeId)) continue;
        const dx = px[i] - qcs[c].cxw;
        const dy = py[i] - qcs[c].cyw;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      if (best >= 0) {
        electronOwner[i] = best;
        boundECharge[best] += q[i];
        boundECount[best] += 1;
      }
    }
    // A bound lepton turns a nucleus into an atom; if the net charge isn't
    // neutral (extra/missing electrons) it's an ion instead.
    for (let c = 0; c < qcs.length; c++) {
      if (boundECount[c] === 0) continue;
      const net = qcs[c].charge + boundECharge[c];
      qcs[c].typeId = Math.abs(net) < 0.5 ? LABEL.atom : LABEL.ion;
    }

    // Build cluster list (quark clusters, with electrons folded into atoms).
    interface Built {
      members: number[];
      cxw: number;
      cyw: number;
      typeId: number;
    }
    const built: Built[] = qcs.map((c) => ({
      members: [...c.members],
      cxw: c.cxw,
      cyw: c.cyw,
      typeId: c.typeId,
    }));
    for (let i = 0; i < k; i++) {
      if (isQuark[i]) continue;
      const owner = electronOwner[i];
      if (owner >= 0) built[owner].members.push(i);
    }
    // Free leptons become their own single-particle clusters; a positive lepton
    // is a positron.
    for (let i = 0; i < k; i++) {
      if (isQuark[i] || electronOwner[i] >= 0) continue;
      const typeId = q[i] > 0.5 ? LABEL.positron : LABEL.electron;
      built.push({ members: [i], cxw: px[i], cyw: py[i], typeId });
    }

    // Stability tracking: match to previous samples by member-index overlap.
    const tracked: TrackedCluster[] = built.map((b) => {
      const members = b.members.map((local) => idx[local]).sort((a, c) => a - c);
      return { id: -1, members, ageSamples: 0 };
    });
    this.matchStability(tracked);
    this.prev = tracked;

    const stableSamples = Math.max(1, Math.round(cfg.stableTime / Math.max(dtSample, 1e-3)));

    // Emit per-particle labels + cluster tags + counts.
    const clusters: ClusterLabel[] = [];
    const counts: Record<string, number> = {};
    for (const info of LABEL_INFO) counts[info.key] = 0;

    for (let b = 0; b < built.length; b++) {
      const t = built[b].typeId;
      const stable = tracked[b].ageSamples >= stableSamples;
      const labelVal = t | (stable ? 1 << 8 : 0);
      for (const local of built[b].members) labels[idx[local]] = labelVal;

      const info = LABEL_INFO.find((l) => l.id === t);
      const key = info ? info.key : "unknown";
      counts[key] = (counts[key] ?? 0) + 1;

      // Mean member velocity so the overlay can carry the tag with its cluster
      // between (slow) classify ticks.
      let mvx = 0;
      let mvy = 0;
      for (const local of built[b].members) {
        mvx += vx[local];
        mvy += vy[local];
      }
      const cnt = built[b].members.length || 1;
      mvx /= cnt;
      mvy /= cnt;

      let tag = info ? info.tag : "?";
      if (t === LABEL.atom || t === LABEL.ion) {
        // H vs He by nucleon (quark) count; ions get a + suffix.
        const quarkCount = built[b].members.filter((lc) => isQuark[lc]).length;
        const base = quarkCount >= 12 ? "He" : "H";
        tag = t === LABEL.ion ? `${base}+` : base;
      }
      clusters.push({
        cx: built[b].cxw,
        cy: built[b].cyw,
        vx: mvx,
        vy: mvy,
        typeId: t,
        tag,
        stable,
      });
    }

    this.lastCounts = counts;
    this.lastClusters = clusters;
    return { labels, clusters, counts };
  }

  /** Carry persistent ids/ages from the previous sample by Jaccard overlap. */
  private matchStability(current: TrackedCluster[]): void {
    const used = new Set<number>();
    for (const cur of current) {
      let bestJ = 0.5; // require >0.5 overlap
      let bestPrev = -1;
      for (let p = 0; p < this.prev.length; p++) {
        if (used.has(p)) continue;
        const j = jaccard(cur.members, this.prev[p].members);
        if (j > bestJ) {
          bestJ = j;
          bestPrev = p;
        }
      }
      if (bestPrev >= 0) {
        used.add(bestPrev);
        cur.id = this.prev[bestPrev].id;
        cur.ageSamples = this.prev[bestPrev].ageSamples + 1;
      } else {
        cur.id = this.nextId++;
        cur.ageSamples = 0;
      }
    }
  }
}

/** Jaccard overlap of two sorted index arrays. */
function jaccard(a: number[], b: number[]): number {
  let i = 0;
  let j = 0;
  let inter = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      inter++;
      i++;
      j++;
    } else if (a[i] < b[j]) i++;
    else j++;
  }
  const uni = a.length + b.length - inter;
  return uni === 0 ? 0 : inter / uni;
}
