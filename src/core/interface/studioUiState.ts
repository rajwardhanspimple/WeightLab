import type { PhysicalMoERow } from '../storage/physicalMoEInventory';
import type { BulkOpSpec } from '../weightMath';

export type BinaryStackMode = 'Layers' | 'Tensors' | 'Experts';

export interface BinaryStackUiState {
  mode: BinaryStackMode | null;
  layerKey: string;
  slot: number;
  projection?: PhysicalMoERow;
  isolated: boolean;
  angle: number;
  pitch: number;
  flat: boolean;
  cursors: Record<string, number>;
}

export type LeftExplorerRoleCategory = 'all' | 'attn' | 'ffn' | 'norm';

export interface LeftExplorerUiState {
  query: string;
  dtypeFilter: string;
  roleCategory: LeftExplorerRoleCategory;
  modifiedOnly: boolean;
  showByteMap: boolean;
}

export type InspectorTab = 'binary' | 'float' | 'precision';

export interface RightInspectorUiState {
  tab: InspectorTab;
  bulkKind: BulkOpSpec['kind'];
  bulkScope: 'slice' | 'tensor';
  bulkFactor: string;
  bulkDelta: string;
  bulkClampMin: string;
  bulkClampMax: string;
  bulkPruneThresh: string;
  bulkPrunePct: string;
  bulkNoiseSigma: string;
  bulkNoiseSeed: string;
  bulkSetVal: string;
}

export interface StudioUiState {
  binaryStack: BinaryStackUiState;
  leftExplorer: LeftExplorerUiState;
  rightInspector: RightInspectorUiState;
}

const MODEL_RESET_BINARY = {
  mode: null as BinaryStackMode | null,
  layerKey: '',
  slot: 0,
  projection: undefined as PhysicalMoERow | undefined,
  isolated: false,
};

export function createInitialStudioUiState(): StudioUiState {
  return {
    binaryStack: {
      ...MODEL_RESET_BINARY,
      angle: -26,
      pitch: 58,
      flat: false,
      cursors: {},
    },
    leftExplorer: {
      query: '',
      dtypeFilter: 'ALL',
      roleCategory: 'all',
      modifiedOnly: false,
      showByteMap: false,
    },
    rightInspector: {
      tab: 'binary',
      bulkKind: 'scale',
      bulkScope: 'tensor',
      bulkFactor: '1.1',
      bulkDelta: '0.01',
      bulkClampMin: '-0.5',
      bulkClampMax: '0.5',
      bulkPruneThresh: '0.05',
      bulkPrunePct: '20',
      bulkNoiseSigma: '0.02',
      bulkNoiseSeed: '42',
      bulkSetVal: '0',
    },
  };
}

export function resetModelSpecificStudioUiState(prev: StudioUiState): StudioUiState {
  return {
    binaryStack: {
      ...prev.binaryStack,
      ...MODEL_RESET_BINARY,
      cursors: {},
    },
    leftExplorer: {
      ...prev.leftExplorer,
      dtypeFilter: 'ALL',
    },
    rightInspector: prev.rightInspector,
  };
}
