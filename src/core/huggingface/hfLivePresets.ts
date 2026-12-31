export interface HfLivePreset {
  demoId:
    | 'deepseek_v4_1_flash_nvfp4'
    | 'kimi_k3_1_pro_nvfp4'
    | 'glm_5_3_nvfp4'
    | 'qwen4_nvfp4'
    | 'ergo_1_nvfp4';
  repoId: string;
  label: string;
  summary: string;
  moeSummaryBadge: string;
  moeExpertCount: number;
  moeArchTag: string;
}

/**
 * Verified public Hugging Face open-weight NVFP4 SafeTensors repositories
 * streamed directly via HTTP Range requests (zero synthetic weights).
 */
export const HF_LIVE_PRESETS: HfLivePreset[] = [
  {
    demoId: 'deepseek_v4_1_flash_nvfp4',
    repoId: 'nvidia/DeepSeek-V4.1-Flash-NVFP4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/DeepSeek-V4.1-Flash-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'DeepSeek MoE · Live HF',
    moeExpertCount: 384,
    moeArchTag: 'DeepSeek MoE (Live HF config)',
  },
  {
    demoId: 'kimi_k3_1_pro_nvfp4',
    repoId: 'nvidia/Kimi-K3.1-Pro-NVFP4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/Kimi-K3.1-Pro-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Kimi MoE · Live HF',
    moeExpertCount: 896,
    moeArchTag: 'Kimi KDA/DSA MoE (Live HF config)',
  },
  {
    demoId: 'glm_5_3_nvfp4',
    repoId: 'nvidia/GLM-5.3-NVFP4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/GLM-5.3-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'GLM MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'GLM DSA MoE (Live HF config)',
  },
  {
    demoId: 'qwen4_nvfp4',
    repoId: 'RadixArk/Qwen4-35B-A3B-NVFP4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (RadixArk/Qwen4-35B-A3B-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Qwen4 MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'Qwen4 Hybrid MoE (Live HF config)',
  },
  {
    demoId: 'ergo_1_nvfp4',
    repoId: 'Tesseract3D/ERGO-NVFP4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (Tesseract3D/ERGO-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Ergo MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'Ergo MoE (Live HF config)',
  },
];
