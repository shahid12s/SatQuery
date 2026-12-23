import { apiRequest } from './api';

export const MODEL_DEFINITIONS = [
  {
    id: 'grounding_dino',
    name: 'Grounding DINO Tiny',
    role: 'Object Detection & Localization',
    endpoint: 'POST /api/v1/route → /api/v1/detect',
    purposes: ['Buildings, ships, roads, vehicles & airports', 'Pixel bounding boxes'],
  },
  {
    id: 'qwen_vl',
    name: 'Qwen3-VL',
    role: 'Summarization & Visual Reasoning',
    endpoint: 'POST /api/v1/route → /api/v1/analyze',
    purposes: ['Image summarization & descriptions', 'Scene layout & reasoning'],
  },
  {
    id: 'land_cover',
    name: 'DFC / SEN12MS Land-Cover',
    role: 'GeoTIFF Mask Statistics',
    endpoint: 'POST /api/v1/land-cover',
    purposes: ['Verified DFC class percentages', 'GeoTIFF classification rasters'],
  },
  {
    id: 'sar_optical',
    name: 'SAR-Optical GeoTIFF',
    role: 'Sentinel-1 & Sentinel-2 Preprocessing',
    endpoint: 'POST /api/v1/sar-optical/detect',
    purposes: ['2%–98% contrast stretching', 'SAR & multispectral GeoTIFF grounding'],
  },
  {
    id: 'change_detection',
    name: 'Siamese ResNet-18',
    role: 'Bi-Temporal Change Detection',
    endpoint: 'POST /api/v1/route → /api/v1/change-detection',
    purposes: ['Before & After optical comparison', 'Red overlay mask & changed-area stats'],
  },
];

export const SUPPORTED_FORMATS = [
  'Sentinel-1 SAR',
  'Sentinel-2 Optical',
  'GeoTIFF',
  'TIFF',
  'PNG',
  'JPG',
  'WEBP',
];

export async function fetchBackendHealth(baseUrl) {
  return apiRequest('/health', { method: 'GET', baseUrl, timeoutMs: 8000 });
}

export async function fetchModelsStatus(baseUrl) {
  return apiRequest('/api/v1/models/status', { method: 'GET', baseUrl, timeoutMs: 8000 });
}

export async function fetchCapabilities(baseUrl) {
  return apiRequest('/api/v1/capabilities', { method: 'GET', baseUrl, timeoutMs: 8000 });
}

export function resolveModelStatus(modelId, liveModels, hasError = false) {
  if (!liveModels) {
    return {
      status: 'unavailable',
      label: hasError ? 'Backend Offline' : 'Checking',
    };
  }

  if (modelId === 'qwen_vl') {
    const entry = liveModels.qwen_vl;
    return {
      status: entry?.loaded ? 'ready' : 'unavailable',
      label: entry?.loaded ? 'Connected (Remote GPU)' : 'Unavailable',
    };
  }

  if (modelId === 'grounding_dino') {
    const entry = liveModels.grounding_dino;
    if (entry?.initialization_error) {
      return { status: 'failed', label: 'Failed' };
    }
    return {
      status: entry?.loaded ? 'ready' : 'available_on_demand',
      label: entry?.loaded ? 'Ready' : 'Available On-Demand',
    };
  }

  if (modelId === 'change_detection') {
    const entry = liveModels.change_detection;
    if (entry?.loaded) {
      return { status: 'ready', label: 'Ready' };
    }
    return {
      status: 'unavailable',
      label: 'Weights Missing',
    };
  }

  return { status: 'available', label: 'GeoTIFF Ready' };
}
