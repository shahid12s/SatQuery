import { apiRequest } from './api';

export const DEMO_MODEL_CATALOG = [
  {
    id: 'qwen_vl',
    name: 'Qwen3-VL-4B-Instruct',
    role: 'Visual Question Answering',
    endpoint: 'POST /api/v1/analyze',
    demoStatus: 'unverified_local',
    demoStatusLabel: 'Demo / Weights Pending',
    purposes: ['Scene descriptions', 'Terrain & land-cover Q&A'],
  },
  {
    id: 'grounding_dino',
    name: 'Grounding DINO Tiny',
    role: 'Object Detection',
    endpoint: 'POST /api/v1/detect',
    demoStatus: 'verified_zeroshot',
    demoStatusLabel: 'Verified Zero-Shot',
    purposes: ['Buildings, ships, roads & water', 'Pixel bounding boxes'],
  },
  {
    id: 'land_cover',
    name: 'Land-Cover Raster',
    role: 'GeoTIFF Mask Statistics',
    endpoint: 'POST /api/v1/land-cover',
    demoStatus: 'verified_raster',
    demoStatusLabel: 'GeoTIFF Masks Only',
    purposes: ['DFC / SEN12MS percentages', 'Forest, urban, water & croplands'],
  },
  {
    id: 'sar_optical',
    name: 'SAR-Optical Processing',
    role: 'Sentinel-1 & Sentinel-2',
    endpoint: 'Single-image GeoTIFF active',
    demoStatus: 'pending_integration',
    demoStatusLabel: 'Paired Fusion Pending',
    purposes: ['SAR & Optical preprocessing', 'Future paired modality fusion'],
  },
  {
    id: 'change_detection',
    name: 'Change Detection Agent',
    role: 'Before / After Comparison',
    endpoint: 'Future Temporal Endpoint',
    demoStatus: 'pending_integration',
    demoStatusLabel: 'Future Integration',
    purposes: ['Compare two time-separated images', 'Construction, vegetation & water changes'],
  },
];

export const SUPPORTED_FORMATS = ['Sentinel-1 SAR', 'Sentinel-2 Optical', 'GeoTIFF', 'TIFF', 'PNG', 'JPG', 'WEBP'];

export async function fetchBackendHealth(baseUrl) {
  return apiRequest('/health', { method: 'GET', baseUrl, timeoutMs: 8000 });
}

export async function fetchModelsStatus(baseUrl) {
  return apiRequest('/api/v1/models/status', { method: 'GET', baseUrl, timeoutMs: 8000 });
}

export async function fetchCapabilities(baseUrl) {
  return apiRequest('/api/v1/capabilities', { method: 'GET', baseUrl, timeoutMs: 8000 });
}
