import * as THREE from 'three';

export interface DisposeObject3DOptions {
  /** Shared textures owned externally (e.g. glyph atlas) to skip during traversal. */
  skipTextures?: ReadonlySet<THREE.Texture>;
}

function disposeTex(
  val: unknown,
  disposed: Set<unknown>,
  skip?: ReadonlySet<THREE.Texture>,
): void {
  if (
    val &&
    typeof val === 'object' &&
    (val as { isTexture?: boolean }).isTexture &&
    !disposed.has(val) &&
    !skip?.has(val as THREE.Texture) &&
    typeof (val as { dispose?: () => void }).dispose === 'function'
  ) {
    disposed.add(val);
    (val as THREE.Texture).dispose();
  }
}

function disposeMaterial(
  mat: THREE.Material,
  disposed: Set<unknown>,
  skip?: ReadonlySet<THREE.Texture>,
): void {
  if (disposed.has(mat)) return;
  disposed.add(mat);
  for (const val of Object.values(mat)) disposeTex(val, disposed, skip);
  const uniforms = (mat as THREE.ShaderMaterial).uniforms;
  if (uniforms) {
    for (const u of Object.values(uniforms)) {
      const v = u?.value;
      if (Array.isArray(v)) for (const item of v) disposeTex(item, disposed, skip);
      else disposeTex(v, disposed, skip);
    }
  }
  mat.dispose();
}

export function disposeObject3D(
  root: THREE.Object3D | null | undefined,
  options?: DisposeObject3DOptions,
): void {
  if (!root) return;
  const disposed = new Set<unknown>();
  const skip = options?.skipTextures;
  root.traverse((obj) => {
    const { geometry, material } = obj as THREE.Object3D & {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    if (geometry && !disposed.has(geometry) && typeof geometry.dispose === 'function') {
      disposed.add(geometry);
      geometry.dispose();
    }
    if (Array.isArray(material)) {
      for (const m of material) if (m) disposeMaterial(m, disposed, skip);
    } else if (material) {
      disposeMaterial(material, disposed, skip);
    }
  });
}

export function disposeGroupChildren(
  parent: THREE.Object3D | null | undefined,
  options?: DisposeObject3DOptions,
): void {
  if (!parent) return;
  while (parent.children.length > 0) {
    const child = parent.children[parent.children.length - 1];
    parent.remove(child);
    disposeObject3D(child, options);
  }
}

export function createInstancedPlaneGeometry(): THREE.InstancedBufferGeometry {
  const basePlane = new THREE.PlaneGeometry(1, 1);
  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.setIndex(basePlane.index ? basePlane.index.clone() : null);
  instGeo.setAttribute('position', basePlane.attributes.position.clone());
  instGeo.setAttribute('uv', basePlane.attributes.uv.clone());
  basePlane.dispose();
  return instGeo;
}

export function createBoxEdgesGeometry(
  width: number,
  height: number,
  depth: number,
): THREE.EdgesGeometry {
  const box = new THREE.BoxGeometry(width, height, depth);
  const edges = new THREE.EdgesGeometry(box);
  box.dispose();
  return edges;
}

export function probeSoftwareWebGL(): boolean {
  let isSoftwareGl = false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (gl) {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) {
        const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL)} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)}`.toLowerCase();
        isSoftwareGl = /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(info);
      }
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    isSoftwareGl = false;
  }
  return isSoftwareGl;
}
