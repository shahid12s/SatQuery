import React, { createContext, useCallback, useContext, useState } from 'react';
import { DEFAULT_API_BASE_URL, DEFAULT_DEMO_MODE } from '../services/api';

const AnalysisContext = createContext(null);

export function AnalysisProvider({ children }) {
  const [userSession, setUserSession] = useState({
    isAuthenticated: false,
    name: '',
    email: '',
  });

  const [apiConfig, setApiConfig] = useState({
    baseUrl: DEFAULT_API_BASE_URL,
    demoMode: DEFAULT_DEMO_MODE,
    confidenceThreshold: 0.25,
  });

  // 'single' (1 image, auto-routed) | 'change_detection' (Before + After pair)
  const [uploadMode, setUploadMode] = useState('single');
  const [primaryImage, setPrimaryImage] = useState(null);
  const [secondaryImage, setSecondaryImage] = useState(null);
  const [messages, setMessages] = useState([]);
  const [selectedDetectionIndex, setSelectedDetectionIndex] = useState(null);
  const [latestRoutingTrace, setLatestRoutingTrace] = useState(null);

  const revokeUrlSafely = (imgObj) => {
    if (imgObj?.previewUrl && imgObj.previewUrl.startsWith('blob:')) {
      try {
        URL.revokeObjectURL(imgObj.previewUrl);
      } catch {
        // ignore
      }
    }
  };

  const updatePrimaryImage = useCallback((nextImage) => {
    setPrimaryImage((prev) => {
      revokeUrlSafely(prev);
      return nextImage;
    });
    setSelectedDetectionIndex(null);
  }, []);

  const updateSecondaryImage = useCallback((nextImage) => {
    setSecondaryImage((prev) => {
      revokeUrlSafely(prev);
      return nextImage;
    });
  }, []);

  const clearSession = useCallback(() => {
    setPrimaryImage((prev) => {
      revokeUrlSafely(prev);
      return null;
    });
    setSecondaryImage((prev) => {
      revokeUrlSafely(prev);
      return null;
    });
    setMessages([]);
    setSelectedDetectionIndex(null);
    setLatestRoutingTrace(null);
  }, []);

  const loginDevSession = useCallback(({ name, email }) => {
    setUserSession({
      isAuthenticated: true,
      name: name || email.split('@')[0] || 'Analyst',
      email,
    });
  }, []);

  const logout = useCallback(() => {
    clearSession();
    setUserSession({
      isAuthenticated: false,
      name: '',
      email: '',
    });
  }, [clearSession]);

  return (
    <AnalysisContext.Provider
      value={{
        userSession,
        loginDevSession,
        logout,
        apiConfig,
        setApiConfig,
        uploadMode,
        setUploadMode,
        primaryImage,
        updatePrimaryImage,
        secondaryImage,
        updateSecondaryImage,
        messages,
        setMessages,
        selectedDetectionIndex,
        setSelectedDetectionIndex,
        latestRoutingTrace,
        setLatestRoutingTrace,
        clearSession,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
}

export function useAnalysis() {
  const ctx = useContext(AnalysisContext);
  if (!ctx) {
    throw new Error('useAnalysis must be used within an AnalysisProvider');
  }
  return ctx;
}
