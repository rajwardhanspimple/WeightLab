import {
  computePairwiseBestTwinsKernel,
  computeSpectralMetricsFromMatrix,
  computeStableRank,
  estimateSpectralAlphaLarge,
  evaluateKLProbeBatchKernel,
  hashBytesHexAsync,
  type KLProbeBatchItemInput,
  type KLProbeDenseBaseline,
} from './computeKernels';

export type ComputeWorkerRequest =
  | {
      id: number;
      type: 'spectralAlphaLarge';
      weights: Float32Array;
      rows: number;
      cols: number;
      maxEvals?: number;
      seed?: number;
    }
  | {
      id: number;
      type: 'expertSpectral';
      weights: Float32Array;
      rows: number;
      cols: number;
    }
  | {
      id: number;
      type: 'pairwiseCosine';
      entries: { expertIndex: number; fingerprint: Float32Array }[];
    }
  | {
      id: number;
      type: 'klProbeBatch';
      probeX: Float32Array;
      items: KLProbeBatchItemInput[];
      denseBaseline: KLProbeDenseBaseline | null;
    }
  | {
      id: number;
      type: 'hashBytesHex';
      bytes: Uint8Array;
    };

export type ComputeWorkerResponse =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string };

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<ComputeWorkerRequest>) => void) | null;
  postMessage: (msg: ComputeWorkerResponse) => void;
};

workerScope.onmessage = async (ev: MessageEvent<ComputeWorkerRequest>) => {
  const req = ev.data;
  try {
    let result: unknown;
    switch (req.type) {
      case 'spectralAlphaLarge':
        result = estimateSpectralAlphaLarge(req.weights, req.rows, req.cols, {
          maxEvals: req.maxEvals,
          seed: req.seed,
        });
        break;
      case 'expertSpectral':
        result = {
          spectral: computeSpectralMetricsFromMatrix(req.weights, req.rows, req.cols),
          stableRankEst: computeStableRank(req.weights, req.rows, req.cols),
        };
        break;
      case 'pairwiseCosine':
        result = computePairwiseBestTwinsKernel(req.entries);
        break;
      case 'klProbeBatch':
        result = evaluateKLProbeBatchKernel(req.probeX, req.items, req.denseBaseline);
        break;
      case 'hashBytesHex':
        result = await hashBytesHexAsync(req.bytes);
        break;
    }
    workerScope.postMessage({ id: req.id, ok: true, result });
  } catch (err) {
    workerScope.postMessage({
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
