export const MAX_UPLOAD_SIZE_MB = 25;
export const MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024;

export const ALLOWED_EXTENSIONS = [
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
  '.tif',
  '.tiff',
  '.bmp',
];

export const SAR_EXTENSIONS = ['.tif', '.tiff', '.png', '.jpg', '.jpeg'];
export const OPTICAL_EXTENSIONS = ['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.webp', '.bmp'];
export const BROWSER_IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp', '.bmp'];

export function getFileExtension(filename = '') {
  const idx = filename.lastIndexOf('.');
  if (idx === -1) return '';
  return filename.slice(idx).toLowerCase();
}

export function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function isGeoTiffExtension(ext) {
  return ext === '.tif' || ext === '.tiff';
}

export function validateSatelliteFile(file, mode = 'optical') {
  if (!file) {
    return { valid: false, error: 'No file selected.' };
  }
  if (file.size === 0) {
    return { valid: false, error: 'Selected file is empty (0 bytes).' };
  }
  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    return {
      valid: false,
      error: `File size (${formatFileSize(file.size)}) exceeds the ${MAX_UPLOAD_SIZE_MB} MB backend limit.`,
    };
  }

  const ext = getFileExtension(file.name);
  const allowed = mode === 'sar' ? SAR_EXTENSIONS : OPTICAL_EXTENSIONS;

  if (!allowed.includes(ext)) {
    return {
      valid: false,
      error: `Unsupported format "${ext || 'unknown'}". Allowed formats: ${allowed.join(', ')}.`,
    };
  }

  return {
    valid: true,
    error: null,
    extension: ext,
    isGeoTiff: isGeoTiffExtension(ext),
    isBrowserRenderable: BROWSER_IMAGE_EXTENSIONS.includes(ext),
  };
}

export function loadBrowserImageDimensions(previewUrl) {
  return new Promise((resolve) => {
    if (!previewUrl) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.onload = () => {
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      resolve(null);
    };
    img.src = previewUrl;
  });
}
