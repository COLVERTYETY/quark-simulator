// Shared structure-type table for the classifier. The numeric ids are written
// into the GPU `labels` buffer (typeId | stable<<8) and mirrored by labelColor()
// in render/particle.wgsl and the legend, so all three stay in sync.

export const LABEL = {
  unknown: 0,
  freeQuark: 1,
  proton: 2,
  neutron: 3,
  meson: 4,
  electron: 5,
  atom: 6,
  baryon: 7,
  nucleus: 8,
  antiproton: 9,
  positron: 10,
  deuteron: 11,
  alpha: 12,
  ion: 13,
} as const;

export type LabelId = (typeof LABEL)[keyof typeof LABEL];

export interface LabelInfo {
  id: number;
  key: string;
  name: string;
  tag: string; // short on-canvas glyph
  color: [number, number, number];
}

export const LABEL_INFO: LabelInfo[] = [
  { id: LABEL.unknown, key: "unknown", name: "unknown", tag: "?", color: [0.55, 0.57, 0.62] },
  { id: LABEL.freeQuark, key: "freeQuark", name: "free quark", tag: "q", color: [0.95, 0.6, 0.3] },
  { id: LABEL.proton, key: "proton", name: "proton", tag: "p+", color: [0.95, 0.35, 0.35] },
  { id: LABEL.neutron, key: "neutron", name: "neutron", tag: "n", color: [0.45, 0.6, 0.95] },
  { id: LABEL.meson, key: "meson", name: "meson", tag: "\u03c0", color: [0.8, 0.5, 0.95] },
  { id: LABEL.electron, key: "electron", name: "electron", tag: "e-", color: [0.4, 0.85, 0.95] },
  { id: LABEL.atom, key: "atom", name: "atom", tag: "H", color: [0.5, 0.9, 0.55] },
  { id: LABEL.baryon, key: "baryon", name: "baryon/cluster", tag: "B", color: [0.95, 0.85, 0.4] },
  { id: LABEL.nucleus, key: "nucleus", name: "nucleus", tag: "Nuc", color: [0.95, 0.45, 0.85] },
  { id: LABEL.antiproton, key: "antiproton", name: "antiproton", tag: "p\u0304", color: [0.35, 0.78, 0.72] },
  { id: LABEL.positron, key: "positron", name: "positron", tag: "e+", color: [0.97, 0.72, 0.4] },
  { id: LABEL.deuteron, key: "deuteron", name: "deuteron", tag: "d", color: [0.66, 0.55, 0.97] },
  { id: LABEL.alpha, key: "alpha", name: "alpha (He nucleus)", tag: "\u03b1", color: [0.97, 0.8, 0.5] },
  { id: LABEL.ion, key: "ion", name: "ion", tag: "ion", color: [0.55, 0.95, 0.85] },
];
