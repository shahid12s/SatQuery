import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AnalysisProvider } from './context/AnalysisContext';
import DashboardLayout from './layouts/DashboardLayout';
import Login from './pages/Login';
import Signup from './pages/Signup';
import Dashboard from './pages/Dashboard';
import ImageUpload from './pages/ImageUpload';
import AnalysisWorkspace from './pages/AnalysisWorkspace';
import AgenticRouter from './pages/AgenticRouter';
import Settings from './pages/Settings';
import ChangeDetection from './ChangeDetection';

export default function App() {
  return (
    <AnalysisProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route path="/signup" element={<Signup />} />

          <Route element={<DashboardLayout />}>
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/upload" element={<ImageUpload />} />
            <Route path="/workspace" element={<AnalysisWorkspace />} />
            <Route path="/router" element={<AgenticRouter />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="/change-detection" element={<ChangeDetection />} />
          </Route>

          <Route path="/" element={<Navigate to="/login" replace />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </BrowserRouter>
    </AnalysisProvider>
  );
}