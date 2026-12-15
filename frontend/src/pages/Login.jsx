import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, ArrowRight, AlertCircle } from 'lucide-react';
import Logo from '../components/Logo';
import { useAnalysis } from '../context/AnalysisContext';

export default function Login() {
  const { loginDevSession } = useAnalysis();
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [error, setError] = useState('');
  const [forgotNotice, setForgotNotice] = useState(false);

  const handleSubmit = (e) => {
    e.preventDefault();
    setError('');

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      setError('Enter a valid email address.');
      return;
    }
    if (!password || password.length < 6) {
      setError('Password must be at least 6 characters.');
      return;
    }

    loginDevSession({ email: trimmedEmail });
    navigate('/dashboard');
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#F6F3EC] p-6 text-[#1E1D1B]">
      <div className="w-full max-w-md space-y-6">
        <div className="flex justify-center">
          <Logo />
        </div>

        <div className="sat-card p-7 space-y-5 shadow-xs">
          <div className="text-center">
            <h1 className="text-xl font-semibold text-[#1E1D1B]">Welcome back</h1>
            <p className="mt-1 text-xs text-[#6E685F]">
              Sign in to start a satellite image analysis session.
            </p>
          </div>

          <form onSubmit={handleSubmit} noValidate className="space-y-4">
            <div>
              <label htmlFor="login-email" className="block text-xs font-medium text-[#4A463F]">
                Email
              </label>
              <input
                id="login-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
                className="mt-1 w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
            </div>

            <div>
              <div className="flex items-center justify-between">
                <label htmlFor="login-password" className="block text-xs font-medium text-[#4A463F]">
                  Password
                </label>
                <button
                  type="button"
                  onClick={() => setForgotNotice((v) => !v)}
                  className="text-xs text-[#2F5D50] hover:underline"
                >
                  Forgot password?
                </button>
              </div>
              <div className="relative mt-1">
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter password"
                  className="w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] py-2 pr-10 pl-3 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((s) => !s)}
                  className="absolute top-1/2 right-3 -translate-y-1/2 text-[#7D766C] hover:text-[#1E1D1B]"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {forgotNotice && (
              <p className="rounded-lg bg-[#EFEAE0] px-3 py-2 text-xs text-[#6E685F]">
                Password reset will connect to FastAPI auth in the backend phase.
              </p>
            )}

            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#6E685F]">
              <input
                type="checkbox"
                checked={rememberMe}
                onChange={(e) => setRememberMe(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-[#DCD3C4] accent-[#2F5D50]"
              />
              <span>Remember me</span>
            </label>

            {error && (
              <div className="flex items-center gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-2.5 text-xs text-[#8B2E2E]">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#2F5D50] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#244A3F]"
            >
              <span>Login</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <p className="text-center text-xs text-[#6E685F]">
            No account?{' '}
            <Link to="/signup" className="font-medium text-[#2F5D50] hover:underline">
              Sign up
            </Link>
          </p>
        </div>

        <p className="text-center text-[11px] text-[#8E867B]">
          Frontend development session • Ready for FastAPI + MySQL auth
        </p>
      </div>
    </div>
  );
}
