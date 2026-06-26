import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { signInWithGoogle, signInWithEmail, signUpWithEmail } from '../../services/authService';
import './SignIn.css';

export default function SignIn() {
  const [isSignUp, setIsSignUp] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();

  const handleGoogleSignIn = async () => {
    console.info('[SignIn] Google sign-in requested');
    setIsLoading(true);
    setError('');
    try {
      const user = await signInWithGoogle();
      console.info('[SignIn] Google sign-in success', { userId: user?.id, email: user?.email });
      navigate('/dashboard');
    } catch (err) {
      console.info('[SignIn] Google sign-in failed', { message: err?.message });
      if (err?.code !== 'auth/popup-closed-by-user') {
        setError(err.message || 'Failed to sign in with Google');
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleEmailSignIn = async (e) => {
    e.preventDefault();
    setIsLoading(true);
    setError('');
    
    const formData = new FormData(e.target);
    const email = formData.get('email');
    const password = formData.get('password');
    const confirmPassword = formData.get('confirm-password');
    
    try {
      console.info('[SignIn] Email auth requested', { mode: isSignUp ? 'signup' : 'signin', email });
      let user;
      if (isSignUp) {
        user = await signUpWithEmail(email, password, confirmPassword);
      } else {
        user = await signInWithEmail(email, password);
      }
      localStorage.setItem('user', JSON.stringify(user));
      console.info('[SignIn] Email auth success', { userId: user?.id, email: user?.email });
      navigate(isSignUp ? '/onboarding' : '/dashboard');
    } catch (err) {
      console.info('[SignIn] Email auth failed', { message: err?.message });
      setError(err.message || 'Authentication failed');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="signin-container">
      <div className="signin-card">
        <div className="signin-header">
          <h1>AccessNav</h1>
          <p>{isSignUp ? 'Create your account' : 'Welcome back'}</p>
        </div>

        {error && (
          <div className="error-message" role="alert">
            {error}
          </div>
        )}

        <button
          onClick={handleGoogleSignIn}
          className="google-btn"
          aria-label="Sign in with Google"
          disabled={isLoading}
        >
          <svg className="google-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
            <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
            <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/>
            <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/>
          </svg>
          {isSignUp ? 'Sign up with Google' : 'Sign in with Google'}
        </button>

        <div className="divider">
          <span>or</span>
        </div>

        <form onSubmit={handleEmailSignIn} className="signin-form">
          <div className="form-group">
            <label htmlFor="email">Email</label>
            <input
              type="email"
              id="email"
              name="email"
              required
              placeholder="your@email.com"
              aria-required="true"
            />
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <input
              type="password"
              id="password"
              name="password"
              required
              placeholder="••••••••"
              aria-required="true"
              minLength="8"
            />
          </div>

          {isSignUp && (
            <div className="form-group">
              <label htmlFor="confirm-password">Confirm Password</label>
              <input
                type="password"
                id="confirm-password"
                name="confirm-password"
                required
                placeholder="••••••••"
                aria-required="true"
                minLength="8"
              />
            </div>
          )}

          <button type="submit" className="submit-btn" aria-label={isSignUp ? 'Create new account' : 'Sign in to AccessNav'} aria-busy={isLoading}>
            {isSignUp ? 'Create Account' : 'Sign In'}
          </button>
        </form>

        <div className="signin-footer">
          <button
            onClick={() => {
              console.info('[SignIn] Toggle mode', { nextMode: !isSignUp ? 'signup' : 'signin' });
              setIsSignUp(!isSignUp);
            }}
            className="toggle-btn"
            aria-pressed={isSignUp}
            aria-label={isSignUp ? 'Switch to sign in' : 'Switch to sign up'}
          >
            {isSignUp
              ? 'Already have an account? Sign in'
              : "Don't have an account? Sign up"}
          </button>
        </div>
      </div>
    </div>
  );
}
