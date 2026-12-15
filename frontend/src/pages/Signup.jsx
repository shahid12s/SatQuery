import React, { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, ArrowRight, AlertCircle } from 'lucide-react';
import Logo from '../components/Logo';
import { useAnalysis } from '../context/AnalysisContext';

function evaluatePasswordStrength(pw) {
  let score = 0;
  if (pw.length >= 8) score += 1;
  if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score += 1;
  if (/\d/.test(pw)) score += 1;
  if (/[^A-Za-z0-9]/.test(pw)) score += 1;

  const levels = [
    { label: 'Too short', color: 'bg-[#D8D0C1]', text: 'text-[#8E867B]' },
    { label: 'Weak', color: 'bg-[#A83838]', text: 'text-[#A83838]' },
    { label: 'Fair', color: 'bg-[#B7791F]', text: 'text-[#B7791F]' },
    { label: 'Good', color: 'bg-[#8C5E3C]', text: 'text-[#8C5E3C]' },
    { label: 'Strong', color: 'bg-[#2F5D50]', text: 'text-[#2F5D50]' },
  ];
  return { score, ...levels[pw ? score : 0] };
}

export default function Signup() {
  const { loginDevSession } = useAnalysis();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState('');

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);

  const handleSubmit = (e) => {
    e.preventDefault();
    setError('');

    if (!fullName.trim() || fullName.trim().length < 2) {
      setError('Enter your full name.');
      return;
    }
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Enter a valid email address.');
      return;
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters.');
      return;
    }
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    loginDevSession({ name: fullName.trim(), email: email.trim() });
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
            <h1 className="text-xl font-semibold text-[#1E1D1B]">Create account</h1>
            <p className="mt-1 text-xs text-[#6E685F]">
              Start analyzing satellite imagery in a private session.
            </p>
          </div>

          <form onSubmit={handleSubmit} noValidate className="space-y-4">
            <div>
              <label htmlFor="signup-name" className="block text-xs font-medium text-[#4A463F]">
                Full name
              </label>
              <input
                id="signup-name"
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Amina Patel"
                className="mt-1 w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="signup-email" className="block text-xs font-medium text-[#4A463F]">
                Email
              </label>
              <input
                id="signup-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
                className="mt-1 w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="signup-password" className="block text-xs font-medium text-[#4A463F]">
                Password
              </label>
              <div className="relative mt-1">
                <input
                  id="signup-password"
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Minimum 8 characters"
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

              <div className="mt-2 space-y-1">
                <div className="grid grid-cols-4 gap-1.5">
                  {[1, 2, 3, 4].map((step) => (
                    <div
                      key={step}
                      className={`h-1 rounded-full ${
                        password && strength.score >= step ? strength.color : 'bg-[#E4DDD0]'
                      }`}
                    />
                  ))}
                </div>
                <div className="flex justify-between text-[11px]">
                  <span className="text-[#8E867B]">Strength</span>
                  <span className={strength.text}>
                    {password ? strength.label : '—'}
                  </span>
                </div>
              </div>
            </div>

            <div>
              <label htmlFor="signup-confirm" className="block text-xs font-medium text-[#4A463F]">
                Confirm password
              </label>
              <input
                id="signup-confirm"
                type={showPassword ? 'text' : 'password'}
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Re-enter password"
                className="mt-1 w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
            </div>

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
              <span>Sign up</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <p className="text-center text-xs text-[#6E685F]">
            Already have an account?{' '}
            <Link to="/login" className="font-medium text-[#2F5D50] hover:underline">
              Login
            </Link>
          </p>
        </div>

        <p className="text-center text-[11px] text-[#8E867B]">
          Credentials are never stored in browser storage
        </p>
      </div>
    </div>
  );
}
