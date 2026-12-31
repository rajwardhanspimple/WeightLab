export type Model3DShape = 'stack' | 'sphere' | 'helix' | 'torus' | 'cylinder' | 'pyramid';

export interface ShapeOption {
  id: Model3DShape;
  label: string;
  description: string;
}

export const MODEL_3D_SHAPES: ShapeOption[] = [
  { id: 'stack', label: 'Stack', description: 'Vertical architectural layer tower' },
  { id: 'sphere', label: 'Sphere', description: 'Concentric spherical neural globe' },
  { id: 'helix', label: 'Helix', description: 'Twin-strand DNA spiral manifold' },
  { id: 'torus', label: 'Torus', description: 'Closed toroidal ring manifold' },
  { id: 'cylinder', label: 'Cylinder', description: '360° cylindrical core drum' },
  { id: 'pyramid', label: 'Pyramid', description: 'Stepped architectural ziggurat' },
];

export interface ShapeProjectionBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

/**
 * Pure, deterministic 3D coordinate transform projecting normalized architectural coordinates
 * (x = feature/width, y = layer depth EMBD->HEAD, z = bank ATTN/RES/FFN) onto selectable 3D model shapes.
 */
export function projectPointToShape(
  x: number,
  y: number,
  z: number,
  bounds: ShapeProjectionBounds,
  shape: Model3DShape,
  exploded = false,
): [number, number, number] {
  if (shape === 'stack') {
    return [x, y, z];
  }

  const spanX = Math.max(1e-3, bounds.maxX - bounds.minX);
  const spanY = Math.max(1e-3, bounds.maxY - bounds.minY);
  const spanZ = Math.max(1e-3, bounds.maxZ - bounds.minZ);
  const midX = (bounds.minX + bounds.maxX) * 0.5;
  const midY = (bounds.minY + bounds.maxY) * 0.5;
  const midZ = (bounds.minZ + bounds.maxZ) * 0.5;

  // Normalized coordinates in [-1, 1]
  const nx = Math.max(-1, Math.min(1, ((x - midX) / (spanX * 0.5)) || 0));
  const ny = Math.max(-1, Math.min(1, ((y - midY) / (spanY * 0.5)) || 0));
  const nz = Math.max(-1, Math.min(1, ((z - midZ) / (spanZ * 0.5)) || 0));

  const expand = exploded ? 1.32 : 1.0;

  if (shape === 'sphere') {
    // South Pole (EMBD, ny=-1) -> Equator (middle layers) -> North Pole (HEAD, ny=+1)
    // Bank depth nz maps cleanly to concentric radial shells (inner FFN, middle RES, outer ATTN)
    const baseR = Math.max(8.5, Math.min(20, spanY * 0.42 + 4.8)) * expand;
    const shellThickness = Math.max(2.6, Math.min(5.2, spanZ * 0.36)) * expand;
    const r = baseR + nz * shellThickness * 0.5;
    const phi = (0.86 - ((ny + 1) * 0.5) * 0.72) * Math.PI; // 0.86pi (south) -> 0.14pi (north)
    const theta = nx * Math.PI * 0.94; // wrap nearly 360° around globe
    const sinPhi = Math.sin(phi);
    return [r * sinPhi * Math.sin(theta), r * Math.cos(phi), r * sinPhi * Math.cos(theta)];
  }

  if (shape === 'helix') {
    // Double-helix spiral: layers climb vertically while twisting through 2.5 full revolutions;
    // ATTN (nz>0) and FFN (nz<0) wind on opposite twin strands around the central RES spine!
    const height = Math.max(16, Math.min(56, spanY * 1.05)) * (exploded ? 1.2 : 1.0);
    const turns = Math.max(1.75, Math.min(4.0, spanY / 10));
    const baseAngle = ((ny + 1) * 0.5) * turns * Math.PI * 2;
    const strandPhase = nz < -0.15 ? Math.PI : 0;
    const radialDist = (Math.abs(nz) < 0.15 ? 2.1 : 6.4 + Math.abs(nz) * 2.2) * expand;
    const localAngle = baseAngle + strandPhase + nx * 0.62;
    const py = ny * height * 0.5 + nx * 0.45;
    return [Math.cos(localAngle) * radialDist, py, Math.sin(localAngle) * radialDist];
  }

  if (shape === 'torus') {
    // Major ring angle u = layer depth (EMBD -> BLK -> HEAD around the donut ring)
    // Minor tube cross-section = feature index nx (around tube) & bank nz (tube radial offset)
    const majorR = Math.max(9.8, Math.min(22, spanY * 0.45 + 5.5)) * expand;
    const minorR = Math.max(2.8, Math.min(5.4, spanX * 0.24)) * expand;
    const u = ((ny + 1) * 0.5) * Math.PI * 1.92 - Math.PI * 0.96;
    const v = nx * Math.PI * 0.92;
    const tubeR = minorR * (0.68 + (nz + 1) * 0.26);
    const ringR = majorR + tubeR * Math.cos(v);
    return [ringR * Math.cos(u), tubeR * Math.sin(v), ringR * Math.sin(u)];
  }

  if (shape === 'cylinder') {
    // Hollow vertical cylindrical drum: layers stack vertically, neurons/weights wrap 360° around walls,
    // banks separate radially (FFN inner ring, RES core ring, ATTN outer ring)
    const height = Math.max(14, Math.min(54, spanY * 1.0)) * (exploded ? 1.18 : 1.0);
    const baseR = Math.max(6.2, Math.min(12.5, spanX * 0.48)) * expand;
    const radialSpread = 2.6 * expand;
    const r = Math.max(2.4, baseR + nz * radialSpread);
    const theta = nx * Math.PI * 0.96;
    return [r * Math.sin(theta), ny * height * 0.5, r * Math.cos(theta)];
  }

  // 'pyramid': stepped architectural ziggurat tapering from wide EMBD base to tight HEAD apex
  const height = Math.max(14, Math.min(54, spanY * 1.05)) * (exploded ? 1.18 : 1.0);
  const progress = (ny + 1) * 0.5; // 0 at bottom -> 1 at top
  const taper = 1.42 - progress * 1.08; // 1.42 at bottom -> 0.34 at apex
  return [(x - midX) * taper * expand, ny * height * 0.5, (z - midZ) * taper * expand];
}
