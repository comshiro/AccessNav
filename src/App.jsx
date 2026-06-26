import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';
import Navigation from './components/Navigation';
import Welcome from './components/pages/Welcome';
import SignIn from './components/pages/SignIn';
import Onboarding from './components/pages/Onboarding';
import Map from './components/pages/Map';
import Profile from './components/pages/Profile';
import NotFound from './components/pages/NotFound';
import './styles/App.css';

function DashboardLayout({ children, mainContentClassName = 'main-content' }) {
  return (
    <div className="app">
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <Navigation />
      <main id="main-content" className={mainContentClassName}>
        {children}
      </main>
    </div>
  );
}

function RouteLogger() {
  const location = useLocation();

  useEffect(() => {
    console.info('[Route]', location.pathname);
  }, [location.pathname]);

  return null;
}

function App() {
  return (
    <Router>
      <RouteLogger />
      <Routes>
        {/* Onboarding flow — no navigation bar */}
        <Route path="/" element={<Welcome />} />
        <Route path="/signin" element={<SignIn />} />
        <Route path="/onboarding" element={<Onboarding />} />

        {/* Main app — with navigation bar */}
        <Route path="/dashboard" element={<DashboardLayout mainContentClassName="main-content map-main-content"><Map /></DashboardLayout>} />
        <Route path="/profile" element={<DashboardLayout><Profile /></DashboardLayout>} />

        {/* Legacy redirects */}
        <Route path="/map" element={<Navigate to="/dashboard" replace />} />
        <Route path="/home" element={<Navigate to="/dashboard" replace />} />

        {/* 404 */}
        <Route path="*" element={<NotFound />} />     
      </Routes>
    </Router>
  );
}

export default App;
