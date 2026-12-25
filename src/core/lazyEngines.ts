/**
 * Cached dynamic import() loaders for secondary engines.
 *
 * Each loader reuses a single module Promise across the lifetime of the page
 * so repeated user actions incur zero duplicate chunk fetches, while keeping
 * all 12 secondary engines out of the initial Studio entry bundle.
 */

type HfLiveLoaderModule = typeof import('./hfLiveLoader');
type ExpertEvaluatorModule = typeof import('./expertEvaluator');
type ExpertStrategyModule = typeof import('./expertStrategy');
type ExpertProfileModule = typeof import('./expertProfile');
type MoeHealthEngineModule = typeof import('./moeHealthEngine');
type MoexCodecModule = typeof import('./moexCodec');
type MoeEngineModule = typeof import('./moeEngine');
type WmapCodecModule = typeof import('./wmapCodec');
type PatchAlgebraModule = typeof import('./patchAlgebra');
type StructureVerifierModule = typeof import('./structureVerifier');
type ByotTelemetryModule = typeof import('./byotTelemetry');
type HopeSolverModule = typeof import('./hopeSolver');

interface CachedLoader<T> {
  load: () => Promise<T>;
  getLoaded: () => T | null;
}

function createCachedLoader<T>(importer: () => Promise<T>): CachedLoader<T> {
  let promise: Promise<T> | null = null;
  let loaded: T | null = null;
  return {
    load: () => {
      if (!promise) {
        promise = importer()
          .then((mod) => {
            loaded = mod;
            return mod;
          })
          .catch((err) => {
            promise = null;
            throw err;
          });
      }
      return promise;
    },
    getLoaded: () => loaded,
  };
}

const hfLiveLoaderCache = createCachedLoader<HfLiveLoaderModule>(() => import('./hfLiveLoader'));
const expertEvaluatorCache = createCachedLoader<ExpertEvaluatorModule>(() => import('./expertEvaluator'));
const expertStrategyCache = createCachedLoader<ExpertStrategyModule>(() => import('./expertStrategy'));
const expertProfileCache = createCachedLoader<ExpertProfileModule>(() => import('./expertProfile'));
const moeHealthEngineCache = createCachedLoader<MoeHealthEngineModule>(() => import('./moeHealthEngine'));
const moexCodecCache = createCachedLoader<MoexCodecModule>(() => import('./moexCodec'));
const moeEngineCache = createCachedLoader<MoeEngineModule>(() => import('./moeEngine'));
const wmapCodecCache = createCachedLoader<WmapCodecModule>(() => import('./wmapCodec'));
const patchAlgebraCache = createCachedLoader<PatchAlgebraModule>(() => import('./patchAlgebra'));
const structureVerifierCache = createCachedLoader<StructureVerifierModule>(() => import('./structureVerifier'));
const byotTelemetryCache = createCachedLoader<ByotTelemetryModule>(() => import('./byotTelemetry'));
const hopeSolverCache = createCachedLoader<HopeSolverModule>(() => import('./hopeSolver'));

export const loadHfLiveLoader = hfLiveLoaderCache.load;
export const getLoadedHfLiveLoader = hfLiveLoaderCache.getLoaded;

export const loadExpertEvaluator = expertEvaluatorCache.load;
export const getLoadedExpertEvaluator = expertEvaluatorCache.getLoaded;

export const loadExpertStrategy = expertStrategyCache.load;
export const getLoadedExpertStrategy = expertStrategyCache.getLoaded;

export const loadExpertProfile = expertProfileCache.load;
export const getLoadedExpertProfile = expertProfileCache.getLoaded;

export const loadMoeHealthEngine = moeHealthEngineCache.load;
export const getLoadedMoeHealthEngine = moeHealthEngineCache.getLoaded;

export const loadMoexCodec = moexCodecCache.load;
export const getLoadedMoexCodec = moexCodecCache.getLoaded;

export const loadMoeEngine = moeEngineCache.load;
export const getLoadedMoeEngine = moeEngineCache.getLoaded;

export const loadWmapCodec = wmapCodecCache.load;
export const getLoadedWmapCodec = wmapCodecCache.getLoaded;

export const loadPatchAlgebra = patchAlgebraCache.load;
export const getLoadedPatchAlgebra = patchAlgebraCache.getLoaded;

export const loadStructureVerifier = structureVerifierCache.load;
export const getLoadedStructureVerifier = structureVerifierCache.getLoaded;

export const loadByotTelemetry = byotTelemetryCache.load;
export const getLoadedByotTelemetry = byotTelemetryCache.getLoaded;

export const loadHopeSolver = hopeSolverCache.load;
export const getLoadedHopeSolver = hopeSolverCache.getLoaded;
